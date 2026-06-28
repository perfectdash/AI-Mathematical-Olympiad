"""
Stateful Python execution sandbox for the mathematical agent solver.
Spawns and manages an isolated background Jupyter kernel via KernelManager.
Handles standard output/error capture, execution timeouts, error traceback cleanups,
re-imports default mathematics libraries during startup, and clears namespaces between runs.
"""

import os
import sys
import re
import time
import queue
import threading
import logging
import contextlib
from typing import Optional
from jupyter_client import KernelManager

logger = logging.getLogger(__name__)

class AIMO3Sandbox:
    """
    An isolated, stateful Jupyter sandbox environment.
    Runs in the background and allows the agent to execute code dynamically.
    """
    
    # Thread-safe port allocator to prevent collision between parallel sandbox instances
    _port_lock = threading.Lock()
    _next_port = 50000

    @classmethod
    def _get_next_ports(cls, count: int = 5) -> list[int]:
        """Allocates a block of sequential unused ports for Jupyter channels."""
        with cls._port_lock:
            ports = list(range(cls._next_port, cls._next_port + count))
            cls._next_port += count
            return ports

    def __init__(self, timeout: float = 10.0):
        """
        Initializes a background Jupyter Kernel.
        
        Args:
            timeout (float): The default execution timeout for single code blocks.
        """
        self._default_timeout = timeout
        self._owns_kernel = False
        self._client = None
        self._km = None

        # Allocate ports for the 5 ZeroMQ channels: shell, iopub, stdin, heartbeat, control
        ports = self._get_next_ports(5)

        # Set environment variables for the kernel process
        env = os.environ.copy()
        env['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
        env['PYDEVD_WARN_EVALUATION_TIMEOUT'] = '0'
        env['JUPYTER_PLATFORM_DIRS'] = '1'
        env['PYTHONWARNINGS'] = 'ignore'
        env['MPLBACKEND'] = 'Agg'  # Non-interactive plotting backend (headless)

        self._km = KernelManager()
        self._km.shell_port = ports[0]
        self._km.iopub_port = ports[1]
        self._km.stdin_port = ports[2]
        self._km.hb_port = ports[3]
        self._km.control_port = ports[4]

        # Start the kernel subprocess
        logger.info("Starting background Jupyter kernel...")
        self._km.start_kernel(env=env, extra_arguments=['--Application.log_level=CRITICAL'])
        
        # Connect blocking client and start communication channels
        self._client = self._km.blocking_client()
        self._client.start_channels()
        
        # Wait until the kernel indicates it's ready to handle messages
        # Use a generous 30s startup timeout so that low execution timeouts
        # don't trigger connection failures on slower machines.
        self._client.wait_for_ready(timeout=30.0)
        self._owns_kernel = True
        logger.info("Jupyter kernel successfully started and channels connected.")

        # Pre-import core mathematical libraries into the stateful session namespace
        self.execute(
            'import math\n'
            'import numpy as np\n'
            'import sympy as sp\n'
            'import itertools\n'
            'import collections\n'
            'import mpmath\n'
            'mpmath.mp.dps = 64\n'
        )

    def _format_error(self, traceback: list[str]) -> str:
        """
        Removes ANSI escape codes (colors) and filters internal IPython paths from
        the traceback to make errors human-readable for the LLM.
        """
        clean_lines = []
        for frame in traceback:
            # Strip ANSI color escape sequences
            clean_frame = re.sub(r'\x1b\[[0-9;]*m', '', frame)
            # Skip frames pointing to internal ipykernel wrapper files
            if 'File "' in clean_frame and 'ipython-input' not in clean_frame:
                continue
            clean_lines.append(clean_frame)
        return ''.join(clean_lines)

    def execute(self, code: str, timeout: Optional[float] = None) -> str:
        """
        Executes a block of Python code in the sandbox and returns its output.
        
        Args:
            code (str): Python source code to run.
            timeout (float, optional): Custom timeout for this execution. Defaults to _default_timeout.
            
        Returns:
            str: Consolidated output (stdout + final evaluation result + stderr or error trace).
        """
        client = self._client
        effective_timeout = timeout or self._default_timeout

        # Send execute request message to shell channel
        msg_id = client.execute(
            code,
            store_history=True,
            allow_stdin=False,
            stop_on_error=False
        )

        stdout_parts = []
        stderr_parts = []
        start_time = time.time()

        # Poll iopub channel messages until kernel returns to idle status
        while True:
            elapsed = time.time() - start_time
            if elapsed > effective_timeout:
                try:
                    self._km.interrupt_kernel()
                except Exception as e:
                    logger.error(f"Failed to interrupt kernel: {e}")
                return f'[ERROR] Execution timed out after {effective_timeout} seconds'

            try:
                # Retrieve next available message on iopub channel (timeout 1s to allow check)
                msg = client.get_iopub_msg(timeout=1.0)
            except queue.Empty:
                continue

            # Ensure we only process messages that belong to our command execution
            if msg.get('parent_header', {}).get('msg_id') != msg_id:
                continue

            msg_type = msg.get('msg_type') or msg.get('header', {}).get('msg_type')
            content = msg.get('content', {})

            if msg_type == 'stream':
                name = content.get('name')
                text = content.get('text')
                if name == 'stdout':
                    stdout_parts.append(text)
                else:
                    stderr_parts.append(text)
            elif msg_type == 'error':
                traceback = content.get('traceback', [])
                stderr_parts.append(self._format_error(traceback))
            elif msg_type in {'execute_result', 'display_data'}:
                data = content.get('data', {})
                text = data.get('text/plain')
                if text:
                    stdout_parts.append(text if text.endswith('\n') else f'{text}\n')
            elif msg_type == 'status':
                if content.get('execution_state') == 'idle':
                    break

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)

        if stderr:
            return f"{stdout.rstrip()}\n{stderr}" if stdout else stderr

        return stdout if stdout.strip() else '[WARN] No output. Use print() to see results.'

    def close(self):
        """Clean up and shutdown the Jupyter kernel subprocess."""
        if self._owns_kernel:
            with contextlib.suppress(Exception):
                if self._client is not None:
                    self._client.stop_channels()
            
            with contextlib.suppress(Exception):
                if self._km is not None:
                    self._km.shutdown_kernel(now=True)
            
            with contextlib.suppress(Exception):
                if self._km is not None:
                    self._km.cleanup_resources()
            
            self._owns_kernel = False
            self._client = None
            self._km = None
            logger.info("Jupyter kernel sandbox successfully shut down.")

    def reset(self):
        """
        Clears the kernel namespace between math problems.
        Runs %reset -f to clear variables, then restores math library pre-imports.
        """
        self.execute(
            '%reset -f\n'
            'import math\n'
            'import numpy as np\n'
            'import sympy as sp\n'
            'import itertools\n'
            'import collections\n'
            'import mpmath\n'
            'mpmath.mp.dps = 64\n'
        )

    def __del__(self):
        """Destructor ensures we don't leave orphaned kernel processes running."""
        self.close()
