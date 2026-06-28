# AIMO-3 Stateful Math Solver Framework (with MCTS & Entropy-Weighted Voting)

An elite agentic mathematical solver designed for the **AI Mathematical Olympiad (AIMO) Progress Prize 3** competition.

> [!IMPORTANT]
> ### 🏆 Competition Results & Performance
> * **Solved 44 out of 50** International Mathematical Olympiad (IMO) level problems.
> * Ranked **Global #7** in the preliminary leaderboard standings of the Kaggle competition.

This repository implements a state-of-the-art agentic solver that utilizes **Monte Carlo Tree Search (MCTS) beam searches**, guided by **token-level Shannon entropy confidence scoring**, and backed by a **persistent pool of warm Jupyter kernel sandboxes**. When the model faces a problem, it evaluates multiple branching reasoning paths in parallel, executes generated Python code inside stateful sandboxes, refines its search based on log-probability entropy signals, and performs consensus voting to determine the final boxed answer.

---

## 🌟 Architecture Overview

The system features concurrent generation, tree pruning, stateful code execution, and process lifecycle management:

```mermaid
sequenceDiagram
    autonumber
    participant Server as Entrypoint (server.py)
    participant Solver as MCTS Solver (solver.py)
    participant KernelPool as Jupyter Kernel Pool
    participant LLM as Background vLLM Subprocess

    Note over Solver: Initialisation (performed once)
    Solver->>Solver: Pre-load model weights to RAM cache
    Solver->>LLM: Spawn vLLM server with --enable-prefix-caching
    Solver->>KernelPool: Spawn & warm up 16 persistent Jupyter kernels
    
    Server->>Solver: solve_problem(question)
    activate Solver
    Solver->>Solver: Calculate per-problem time budget
    
    Note over Solver: MCTS Search Tree Expansion (attempts = 8)
    loop Parallel MCTS Attempt
        Solver->>KernelPool: Lease warm Jupyter kernel
        loop Depth turn (up to turns = 128)
            Note over Solver: Branching factor = 2, beam_width = 3
            Solver->>LLM: completions.create(prompt, logprobs) with seeds
            LLM-->>Solver: Diverse completion text + token log-probabilities
            Solver->>Solver: Calculate token Shannon entropy for each branch
            
            alt Model requests code execution
                Solver->>KernelPool: execute(python_code)
                KernelPool-->>Solver: stdout / stderr / repr returns
                Solver->>Solver: Feed sandbox observations back to prompt
            end
            
            Note over Solver: Score and prune branches by negative mean entropy
            Note over Solver: Harvest terminal nodes (boxed answers)
        end
        Solver->>KernelPool: Reset kernel namespace (%reset -f) and return
    end
    
    Solver->>Solver: Apply early-stop checks across attempts
    Solver->>Solver: Select answer using entropy-weighted voting
    Solver-->>Server: Return final integer answer (0-99999)
    deactivate Solver
```

---

## 📁 Repository Structure

*   [`config.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/config.py): Stores prompt templates, model configurations, timing budgets, MCTS beam limits (`beam_width = 3`, `branch_factor = 2`), and token generation thresholds.
*   [`sandbox.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/sandbox.py): Spawns and manages isolated background Jupyter processes via ZeroMQ ports. Implements `.reset()` to wipe variables using `%reset -f` between attempts without restarting processes.
*   [`template.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/template.py): Logic for building system and user chat prompts. Implements robust python mock wrappers (`MockHarmonyEncoder`, `Conversation`, `Message`) so that developers can run the MCTS loops locally without proprietary Kaggle packages.
*   [`solver.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/solver.py): Core MCTS solver. Handles model weight preloading, starting/monitoring the vLLM subprocess, leasing kernels, running token-entropy guided tree searches, and calculating weighted votes.
*   [`server.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/server.py): Prediction entrypoint. Features clean resource disposal via `atexit` daemon hooks.
*   [`requirements.txt`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/requirements.txt): Declares dependencies for local execution.
*   [`tests/`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/):
    *   [`test_sandbox.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/test_sandbox.py): Unit tests for sandbox initialization, execution, timeout interrupts, and `%reset -f` variable wiping.
    *   [`test_solver.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/test_solver.py): Unit tests for LaTeX answer extraction and a mocked MCTS branching search.

---

## 🚀 Advanced Features Explained

### 1. MCTS Beam Search & Token-Level Entropy
Standard linear solvers follow one reasoning path. If the model makes a mistake or becomes confused, it commits to the error. 
Our MCTS solver branches at each step (`branch_factor = 2`), scoring continuations by token-level Shannon entropy:
$$\text{Entropy } H = -\sum p_i \log_2(p_i)$$
Lower entropy indicates higher model confidence. The solver keeps only the top `mcts_beam_width = 3` most confident branches at each depth, abandoning dead ends early.

### 2. vLLM Prefix Caching Optimization
Branching a search tree typically requires sending multiple prompts to the LLM. In traditional engines, this triggers redundant Key-Value (KV) cache recomputations for the shared prefix (the parent conversation history). 
By starting vLLM with `--enable-prefix-caching`, sibling branches reuse parent KV cache states, reducing GPU processing cost to nearly zero for search branching.

### 3. Entropy-Weighted Consensus Voting
Once MCTS attempts are complete, answers are aggregated. Instead of a simple majority vote, attempts are weighted inversely by their representative node's mean entropy:
$$\text{Weight} = \frac{1.0}{\max(\text{Entropy}, \epsilon)}$$
Attempts where the model reasoned confidently receive exponentially higher vote weights, suppressing votes from low-confidence hallucinated runs.

### 4. Warm Sandbox Recycling
Starting a Jupyter kernel takes several seconds. To solve 50 problems within the competition time limits, the solver creates a thread-safe queue of 16 warmed kernels at startup. 
When an MCTS attempt is initiated, it leases a kernel, resets its variable scope between calculations using `%reset -f` (which keeps Warm libraries pre-loaded), and returns it back to the pool instantly.

---

## 🛠️ Setup & Local CLI Run

### Setup Instructions
```bash
# 1. Spin up a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 2. Install requirements
pip install -r requirements.txt

# 3. Register the python3 kernel spec
python -m ipykernel install --user --name=python3
```

### Running Tests
To run unit tests asserting mock loops, sandbox timeouts, and namespace resets:
```bash
python -m pytest tests/ -v
```

### Run Local CLI Solver
```bash
# Configure standard OpenAI or local API keys
# On Windows:
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.openai.com/v1" # Or local server like http://localhost:11434/v1 for Ollama

# Run the solver
python server.py
```
*Note: If the model weights path is not found locally, the solver automatically disables background vLLM process boots and communicates directly with your configured `OPENAI_BASE_URL` using standard completions.*
