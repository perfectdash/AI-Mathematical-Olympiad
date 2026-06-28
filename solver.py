"""
Agentic Monte Carlo Tree Search (MCTS) Solver for the AI Mathematical Olympiad (AIMO-3).
Implements tree-search-based reasoning over mathematical dialog turns.
Highlights:
- Parallel model weight pre-warming via page cache loads.
- Background vLLM subprocess management.
- Warm Jupyter kernel pools with namespace resets between questions.
- Token Shannon entropy scoring to evaluate branch confidence.
- MCTS Beam Search over reasoning/sandbox actions.
- Entropy-weighted voting for attempt consensus.
"""

import os
import re
import gc
import math
import time
import queue
import logging
import subprocess
import threading
import dataclasses
from copy import deepcopy
from typing import Optional, Any
from concurrent.futures import as_completed, ThreadPoolExecutor

import pandas as pd
import polars as pl
from openai import OpenAI

from config import CFG
from sandbox import AIMO3Sandbox
from template import (
    AIMO3Template,
    HAS_HARMONY,
    Message,
    Role,
    ToolNamespaceConfig,
    Author,
    TextContent,
    Conversation,
    load_harmony_encoding,
    HarmonyEncodingName
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# MCTS Search Node
# -----------------------------------------------------------------------------

@dataclasses.dataclass
class MCTSNode:
    """
    A single hypothesis node in the MCTS beam search tree.
    Holds the dialogue context and logs token Shannon entropy confidence metrics.
    """
    conversation: Conversation
    step_entropies: list = dataclasses.field(default_factory=list)
    total_tokens: int = 0
    python_calls: int = 0
    python_errors: int = 0
    answer: Optional[int] = None
    is_terminal: bool = False

    @property
    def depth(self) -> int:
        """Number of generation steps taken to reach this node."""
        return len(self.step_entropies)

    @property
    def mean_entropy(self) -> float:
        """Averages token Shannon entropies (lower = more confident)."""
        if not self.step_entropies:
            return float('inf')
        return sum(self.step_entropies) / len(self.step_entropies)

    def beam_score(self) -> float:
        """Negative mean entropy to sort search beams in descending order."""
        return -self.mean_entropy


# -----------------------------------------------------------------------------
# Code Execution Tool Wrapper
# -----------------------------------------------------------------------------

class AIMO3Tool:
    """
    Wraps an AIMO3Sandbox to expose Python execution utility.
    Auto-wraps naked final expressions in print() statements.
    """

    def __init__(self, local_jupyter_timeout: float, tool_prompt: str, sandbox: Optional[AIMO3Sandbox] = None):
        self._local_jupyter_timeout = local_jupyter_timeout
        self._tool_prompt = tool_prompt
        self._jupyter_session = sandbox
        self._owns_session = sandbox is None
        self._execution_lock = threading.Lock()
        self._init_lock = threading.Lock()

    def _ensure_session(self):
        """Lazily starts a new sandbox if none was passed."""
        if self._jupyter_session is None:
            with self._init_lock:
                if self._jupyter_session is None:
                    self._jupyter_session = AIMO3Sandbox(timeout=self._local_jupyter_timeout)

    def _ensure_last_print(self, code: str) -> str:
        """Appends print() around the last line if it is a plain evaluation expression."""
        lines = code.strip().split('\n')
        if not lines:
            return code
        last_line = lines[-1].strip()
        if 'print' in last_line or 'import' in last_line or not last_line or last_line.startswith('#'):
            return code
        lines[-1] = f"print({last_line})"
        return '\n'.join(lines)

    @property
    def instruction(self) -> str:
        return self._tool_prompt

    @property
    def tool_config(self) -> ToolNamespaceConfig:
        return ToolNamespaceConfig(
            name='python',
            description=self.instruction,
            tools=[]
        )

    def _make_response(self, output: str, channel: Optional[str] = None) -> Message:
        """Creates a tool message response structured for Harmony conversation logs."""
        content = TextContent(text=output)
        author = Author(role=Role.TOOL, name='python')
        message = Message(author=author, content=[content]).with_recipient('assistant')
        if channel:
            message = message.with_channel(channel)
        return message

    def process_sync_plus(self, message: Message) -> list[Message]:
        """Runs the python code inside the sandbox and returns the wrapped result."""
        self._ensure_session()
        raw_script = message.content[0].text
        final_script = self._ensure_last_print(raw_script)

        # Sandbox interactions are serialized to prevent thread race states
        with self._execution_lock:
            try:
                output = self._jupyter_session.execute(final_script)
            except Exception as exc:
                output = f'[ERROR] {exc}'

        return [self._make_response(output, channel=message.channel)]


# -----------------------------------------------------------------------------
# AIMO3 MCTS Solver Engine
# -----------------------------------------------------------------------------

class AIMO3Solver:
    """
    Spawns background completion endpoints, warms up sandboxes,
    and runs multi-attempt Monte Carlo Tree Searches on questions.
    """

    def __init__(self, cfg=CFG, port: int = 8000):
        self.cfg = cfg
        self.port = port
        self.base_url = f'http://127.0.0.1:{port}/v1'
        self.api_key = 'sk-local'
        self.template = AIMO3Template()

        # Load tokenizer / Harmony utilities
        harmony_name = HarmonyEncodingName.HARMONY_GPT_OSS if HAS_HARMONY else "harmony-gpt-oss"
        self.encoding = load_harmony_encoding(harmony_name)
        
        # Retrieve assistant stop token configurations (only supported with Harmony encoding)
        if hasattr(self.encoding, "stop_tokens_for_assistant_actions"):
            self.stop_token_ids = self.encoding.stop_tokens_for_assistant_actions()
        else:
            self.stop_token_ids = []

        # Verify whether model weight path exists (Kaggle inference vs local machine)
        self.is_kaggle = os.path.exists(self.cfg.model_path)

        if self.is_kaggle:
            # Step 1: Preload weights into RAM page caches to decrease vLLM startup lag
            self._preload_model_weights()
            # Step 2: Start background vLLM OpenAI API endpoint
            self.server_process = self._start_server()
        else:
            logger.warning(
                f"Model weight path not found at {self.cfg.model_path}. "
                "Skipping model preloading and vLLM server boot. "
                "Connecting client directly to active endpoint env (OPENAI_BASE_URL)."
            )

        # Step 3: Setup OpenAI client
        api_key_env = os.environ.get("OPENAI_API_KEY", self.api_key)
        base_url_env = os.environ.get("OPENAI_BASE_URL", self.base_url)
        self.client = OpenAI(
            base_url=base_url_env,
            api_key=api_key_env,
            timeout=self.cfg.session_timeout
        )

        if self.is_kaggle:
            self._wait_for_server()

        # Step 4: Warming up sandbox pool
        self._initialize_kernels()

        # Time management settings
        self.notebook_start_time = time.time()
        self.problems_remaining = 50

    def _preload_model_weights(self) -> None:
        """Preloads weights to OS page cache to minimize starting latencies."""
        print(f"Preloading model weight files from {self.cfg.model_path} into OS page cache...")
        start_t = time.time()
        files = []
        size = 0
        
        for root, _, filenames in os.walk(self.cfg.model_path):
            for f in filenames:
                path = os.path.join(root, f)
                if os.path.isfile(path):
                    files.append(path)
                    size += os.path.getsize(path)

        def _read_chunk(path: str):
            with open(path, 'rb') as file_obj:
                while file_obj.read(1024 * 1024 * 1024):
                    pass

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as executor:
            list(executor.map(_read_chunk, files))
            
        elapsed = time.time() - start_t
        print(f"Buffered {len(files)} files ({size / 1e9:.2f} GB) in {elapsed:.2f} seconds.\n")

    def _start_server(self) -> subprocess.Popen:
        """Spawns the background vLLM engine subprocess."""
        cmd = [
            sys.executable,
            '-m', 'vllm.entrypoints.openai.api_server',
            '--seed',                  str(self.cfg.seed),
            '--model',                 self.cfg.model_path,
            '--served-model-name',     self.cfg.served_model_name,
            '--tensor-parallel-size',  '1',
            '--max-num-seqs',          str(self.cfg.batch_size),
            '--gpu-memory-utilization', str(self.cfg.gpu_memory_utilization),
            '--host',                  '127.0.0.1',
            '--port',                  str(self.port),
            '--dtype',                 self.cfg.dtype,
            '--kv-cache-dtype',        self.cfg.kv_cache_dtype,
            '--max-model-len',         str(self.cfg.context_tokens),
            '--stream-interval',       str(self.cfg.stream_interval),
            '--async-scheduling',
            '--disable-log-stats',
            '--enable-prefix-caching'
        ]
        self.log_file = open('vllm_server.log', 'w')
        return subprocess.Popen(
            cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

    def _wait_for_server(self):
        """Polls model models endpoint until vLLM indicates it is ready."""
        print("Waiting for vLLM completion server...")
        start_t = time.time()
        for _ in range(self.cfg.server_timeout):
            ret = self.server_process.poll()
            if ret is not None:
                self.log_file.flush()
                with open('vllm_server.log', 'r') as lf:
                    logs = lf.read()
                raise RuntimeError(f"Server crashed during initialization with code {ret}. Logs:\n{logs}")
            try:
                self.client.models.list()
                print(f"vLLM server is online (took {time.time() - start_t:.2f} seconds).\n")
                return
            except Exception:
                time.sleep(1)
        raise RuntimeError("vLLM server connection timed out.")

    def _initialize_kernels(self) -> None:
        """Pre-warms background sandbox runtimes concurrently."""
        print(f"Concurrently initializing pool of {self.cfg.workers} sandboxes...")
        start_t = time.time()
        self.sandbox_pool = queue.Queue()

        def _spawn():
            return AIMO3Sandbox(timeout=self.cfg.jupyter_timeout)

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as executor:
            futures = [executor.submit(_spawn) for _ in range(self.cfg.workers)]
            for fut in as_completed(futures):
                self.sandbox_pool.put(fut.result())
                
        print(f"Jupyter sandbox pool warmed up in {time.time() - start_t:.2f} seconds.\n")

    def _scan_for_answer(self, text: str) -> Optional[int]:
        """Scrape numerical boxed answers or plain ending answers from responses."""
        pattern = r'\\boxed\s*\{\s*([0-9,]+)\s*\}'
        matches = re.findall(pattern, text)
        if matches:
            try:
                val = int(matches[-1].replace(',', ''))
                if 0 <= val <= 99999:
                    return val
            except ValueError:
                pass

        # Secondary fallback
        pattern_fallback = r'final\s+answer\s+is\s*([0-9,]+)'
        matches_fb = re.findall(pattern_fallback, text, re.IGNORECASE)
        if matches_fb:
            try:
                val = int(matches_fb[-1].replace(',', ''))
                if 0 <= val <= 99999:
                    return val
            except ValueError:
                pass
        return None

    def _compute_mean_entropy(self, logprobs_buffer: list) -> float:
        """Computes the Shannon entropy of log probability arrays."""
        if not logprobs_buffer:
            return float('inf')
            
        total_ent = 0.0
        tokens_count = 0
        
        for top_dict in logprobs_buffer:
            # Handle both Harmony dictionary outputs and standard completions objects
            top_probs = top_dict
            if hasattr(top_dict, "top_logprobs"):
                # Handle standard OpenAI structure if it maps as an object
                top_probs = {x.token: x.logprob for x in top_dict.top_logprobs}
            elif not isinstance(top_dict, dict):
                continue
                
            entropy = 0.0
            for token, log_pr in top_probs.items():
                prob = math.exp(log_pr)
                if prob > 0:
                    entropy -= prob * math.log2(prob)
            total_ent += entropy
            tokens_count += 1

        return total_ent / tokens_count if tokens_count > 0 else float('inf')

    # -------------------------------------------------------------------------
    # MCTS Generation turns
    # -------------------------------------------------------------------------

    def _generate_step(
        self,
        node: MCTSNode,
        local_tool: AIMO3Tool,
        seed: int,
        stop_event: threading.Event,
        deadline: float
    ) -> Optional[MCTSNode]:
        """Queries the model for a single turn and applies sandbox executions."""
        if stop_event.is_set() or time.time() > deadline:
            return None

        conversation = node.conversation
        prompt_val = self.encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)

        if isinstance(prompt_val, list):
            max_tokens = self.cfg.context_tokens - len(prompt_val)
        else:
            # Estimate character-to-token ratio in local mock mode
            max_tokens = self.cfg.context_tokens - (len(prompt_val) // 4)

        if max_tokens < self.cfg.buffer_tokens:
            return None

        # Build execution arguments
        completion_args = {
            "model": self.cfg.served_model_name,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens,
            "prompt": prompt_val,
            "seed": seed,
            "stream": True,
        }

        # Extra body options are specific to the vLLM harmony completions interface
        if HAS_HARMONY:
            completion_args["logprobs"] = self.cfg.top_logprobs
            completion_args["extra_body"] = {
                'min_p': self.cfg.min_p,
                'stop_token_ids': self.stop_token_ids,
                'return_token_ids': True
            }
        else:
            # Fallback for standard completion engines
            completion_args["logprobs"] = self.cfg.top_logprobs

        try:
            stream = self.client.completions.create(**completion_args)
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            return None

        token_buffer = []
        text_chunks = []
        logprobs_buffer = []
        inline_answer = None

        try:
            for chunk in stream:
                if stop_event.is_set() or time.time() > deadline:
                    break

                choice = chunk.choices[0]
                # vLLM Harmony provides token_ids
                new_tokens = getattr(choice, "token_ids", None)
                new_text = getattr(choice, "text", "")

                if new_text:
                    text_chunks.append(new_text)

                if new_tokens:
                    token_buffer.extend(new_tokens)
                elif new_text:
                    # Mock text tokens fallback
                    token_buffer.append(new_text)

                # Accumulate log probability values
                chunk_logprobs = getattr(choice, "logprobs", None)
                if chunk_logprobs is not None:
                    # Harmony provides top_logprobs
                    top_lp = getattr(chunk_logprobs, "top_logprobs", None)
                    if top_lp:
                        logprobs_buffer.extend(top_lp)
                    elif hasattr(chunk_logprobs, "token_logprobs"):
                        # standard completions fallback
                        pass

                # Scan sliding window for boxed integer answers to shortcut execution
                if '}' in new_text:
                    search_text = "".join(text_chunks[-self.cfg.search_tokens:])
                    answer = self._scan_for_answer(search_text)
                    if answer is not None:
                        inline_answer = answer
                        break
        finally:
            stream.close()

        if not token_buffer:
            return None

        step_entropy = self._compute_mean_entropy(logprobs_buffer)
        new_messages = self.encoding.parse_messages_from_completion_tokens(token_buffer, Role.ASSISTANT)

        # Build child node conversation
        child_conversation = Conversation.from_messages(
            list(conversation.messages) + list(new_messages)
        )

        child = MCTSNode(
            conversation=child_conversation,
            step_entropies=list(node.step_entropies) + [step_entropy],
            total_tokens=node.total_tokens + len(token_buffer),
            python_calls=node.python_calls,
            python_errors=node.python_errors
        )

        last_message = new_messages[-1]

        # Process recipient state
        if last_message.channel == 'final':
            ans_text = last_message.content[0].text
            child.answer = self._scan_for_answer(ans_text) or inline_answer
            child.is_terminal = True
        elif inline_answer is not None:
            child.answer = inline_answer
            child.is_terminal = True
        elif last_message.recipient == 'python' or "```python" in "".join(str(c) for c in last_message.content):
            # Model calls python sandbox
            child.python_calls += 1
            tool_res = local_tool.process_sync_plus(last_message)
            res_text = tool_res[0].content[0].text

            if '[ERROR]' in res_text or 'Traceback' in res_text or 'Error:' in res_text:
                child.python_errors += 1

            child.conversation = Conversation.from_messages(
                list(child.conversation.messages) + list(tool_res)
            )

        return child

    # -------------------------------------------------------------------------
    # MCTS Core: Beam Search attempt execution
    # -------------------------------------------------------------------------

    def _mcts_attempt(
        self,
        problem: str,
        system_prompt: str,
        attempt_index: int,
        stop_event: threading.Event,
        deadline: float
    ) -> dict:
        """Executes a single Monte Carlo Tree Search branch attempt with Beam selection."""
        if stop_event.is_set() or time.time() > deadline:
            return {
                'Attempt': attempt_index + 1,
                'Answer': None,
                'Python Calls': 0,
                'Python Errors': 0,
                'Response Length': 0,
                'Entropy': float('inf')
            }

        # Derive a deterministic seed per attempt
        attempt_seed = int(math.pow(self.cfg.seed + attempt_index, 2))
        sandbox = None

        try:
            sandbox = self.sandbox_pool.get(timeout=self.cfg.sandbox_timeout)
            local_tool = AIMO3Tool(
                local_jupyter_timeout=self.cfg.jupyter_timeout,
                tool_prompt=self.cfg.tool_prompt,
                sandbox=sandbox
            )

            # Initialize search tree root
            initial_msgs = self.template.apply_chat_template(system_prompt, problem, local_tool.tool_config)
            root = MCTSNode(conversation=Conversation.from_messages(initial_msgs))

            beam: list[MCTSNode] = [root]
            terminal_nodes: list[MCTSNode] = []
            inner_workers = self.cfg.mcts_beam_width * self.cfg.mcts_branch_factor

            # Expand nodes up to CFG.turns depth
            for depth in range(self.cfg.turns):
                if stop_event.is_set() or time.time() > deadline or not beam:
                    break

                # Prepare branch extensions concurrently
                expansion_tasks = [
                    (node, attempt_seed + depth * 1000 + bi * 100 + br)
                    for bi, node in enumerate(beam)
                    for br in range(self.cfg.mcts_branch_factor)
                ]

                next_gen = []
                with ThreadPoolExecutor(max_workers=inner_workers) as inner_exec:
                    future_map = {
                        inner_exec.submit(
                            self._generate_step, node, local_tool, seed, stop_event, deadline
                        ): node
                        for node, seed in expansion_tasks
                    }
                    for fut in as_completed(future_map):
                        child = fut.result()
                        if child is not None:
                            next_gen.append(child)

                if not next_gen:
                    break

                # Sort by confidence score (descending)
                next_gen.sort(key=lambda n: n.beam_score(), reverse=True)

                # Keep terminal nodes (completed answers)
                terminal_nodes.extend(n for n in next_gen if n.is_terminal)

                # Update the active search beam
                beam = [n for n in next_gen if not n.is_terminal][:self.cfg.mcts_beam_width]

            best_answer = None
            best_entropy = float('inf')

            if terminal_nodes:
                # Rank terminals by ascending mean entropy
                terminal_nodes.sort(key=lambda n: n.mean_entropy)
                best_node = terminal_nodes[0]
                best_answer = best_node.answer
                best_entropy = best_node.mean_entropy

            all_nodes = terminal_nodes + beam
            total_tokens = sum(n.total_tokens for n in all_nodes)
            total_calls = sum(n.python_calls for n in all_nodes)
            total_errs = sum(n.python_errors for n in all_nodes)

        except Exception as e:
            logger.error(f"Attempt search failed: {e}", exc_info=True)
            total_tokens = 0
            total_calls = 0
            total_errs = 0
            best_answer = None
            best_entropy = float('inf')
        finally:
            if sandbox is not None:
                sandbox.reset()
                self.sandbox_pool.put(sandbox)

        return {
            'Attempt': attempt_index + 1,
            'Response Length': total_tokens,
            'Python Calls': total_calls,
            'Python Errors': total_errs,
            'Entropy': best_entropy,
            'Answer': best_answer
        }

    # -------------------------------------------------------------------------
    # Answer Selection & Consensus Voting
    # -------------------------------------------------------------------------

    def _select_answer(self, detailed_results: list) -> int:
        """Selects answer using entropy-weighted voting: weight = 1.0 / max(entropy, eps)."""
        weights = defaultdict(float)
        votes = defaultdict(int)

        for res in detailed_results:
            ans = res['Answer']
            ent = res['Entropy']

            if ans is not None:
                # Higher confidence (lower entropy) gets higher weight
                w = 1.0 / max(ent, 1e-9)
                weights[ans] += w
                votes[ans] += 1

        scored = [
            {'answer': ans, 'votes': votes[ans], 'score': weights[ans]}
            for ans in weights
        ]
        scored.sort(key=lambda x: x['score'], reverse=True)

        # Print detailed voting table
        vote_df = pd.DataFrame(
            [(x['answer'], x['votes'], x['score']) for x in scored],
            columns=['Answer', 'Votes', 'Score']
        )
        print("\n--- Voting Consensus ---")
        print(vote_df.round({'Score': 3}).to_string(index=False))

        if not scored:
            print("\nFinal Answer: 0 (No consensus)\n")
            return 0

        winner = scored[0]['answer']
        print(f"\nFinal Selected Answer: {winner}\n")
        return winner

    # -------------------------------------------------------------------------
    # Public interfaces
    # -------------------------------------------------------------------------

    def solve_problem(self, problem: str) -> int:
        """
        Solves a single mathematical problem statement.
        Calculates remaining timing budget, runs parallel searches,
        early stops if a consensus is reached, and returns final voted selection.
        """
        print(f"\n--- Solving Problem ---\n{problem}\n")
        user_input = f"{problem} {self.cfg.preference_prompt}"

        # Calculate time budgets
        elapsed = time.time() - self.notebook_start_time
        time_left = self.cfg.notebook_limit - elapsed
        others_left = max(0, self.problems_remaining - 1)
        reserved_t = others_left * self.cfg.base_problem_timeout

        budget = time_left - reserved_t
        budget = min(budget, self.cfg.high_problem_timeout)
        budget = max(budget, self.cfg.base_problem_timeout)
        deadline = time.time() + budget

        print(f"Budget allocated: {budget:.2f} seconds | Deadline: {deadline:.2f}\n")

        detailed_results = []
        valid_answers = []
        stop_event = threading.Event()

        # Drive attempts concurrently
        with ThreadPoolExecutor(max_workers=self.cfg.workers) as executor:
            futures = [
                executor.submit(
                    self._mcts_attempt,
                    user_input,
                    self.cfg.system_prompt,
                    i,
                    stop_event,
                    deadline
                )
                for i in range(self.cfg.attempts)
            ]

            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    detailed_results.append(res)
                    if res['Answer'] is not None:
                        valid_answers.append(res['Answer'])

                    # Early stop check: does our top answer meet early stop threshold?
                    counts = Counter(valid_answers).most_common(1)
                    if counts and counts[0][1] >= self.cfg.early_stop:
                        stop_event.set()
                        for f in futures:
                            f.cancel()
                        break
                except Exception as exc:
                    print(f"Attempt failed during search: {exc}")

        # Ensure all pending processes halt
        stop_event.set()
        self.problems_remaining = max(0, self.problems_remaining - 1)

        # Print attempts summaries
        if detailed_results:
            sum_df = pd.DataFrame(detailed_results)
            print("\n--- Attempts Summary ---")
            print(sum_df.round({'Entropy': 3}).to_string(index=False))

        if not valid_answers:
            print("\nFinal Answer: 0 (No valid answers returned)\n")
            return 0

        return self._select_answer(detailed_results)

    def __del__(self):
        """Cleans up the background vLLM subprocesses and kernel pools."""
        if hasattr(self, 'server_process'):
            try:
                self.server_process.terminate()
                self.server_process.wait()
            except Exception:
                pass

        if hasattr(self, 'log_file'):
            try:
                self.log_file.close()
            except Exception:
                pass

        if hasattr(self, 'sandbox_pool'):
            while not self.sandbox_pool.empty():
                try:
                    sb = self.sandbox_pool.get_nowait()
                    sb.close()
                except Exception:
                    pass
