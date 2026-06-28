"""
Automated unit tests for the AIMO3Sandbox execution environment.
Verifies that background Jupyter kernels spin up, support imports,
handle runtime division errors, and enforce strict execution timeouts.
"""

import pytest
from sandbox import AIMO3Sandbox

def test_sandbox_initialization():
    """Verifies that the Jupyter kernel and blocking client initialize correctly."""
    sandbox = AIMO3Sandbox(timeout=5.0)
    try:
        assert sandbox._km is not None, "KernelManager was not initialized."
        assert sandbox._client is not None, "Jupyter client was not initialized."
        assert sandbox._owns_kernel is True, "Sandbox does not own the kernel."
    finally:
        sandbox.close()

def test_sandbox_successful_execution():
    """Verifies that simple Python code executes blockingly and captures standard output."""
    sandbox = AIMO3Sandbox(timeout=5.0)
    try:
        # Check standard arithmetic output
        res = sandbox.execute("print(15 + 27)")
        assert res.strip() == "42", f"Expected '42', got '{res}'"
        
        # Check variable persistence across multi-line executions
        sandbox.execute("my_var = 100")
        res_var = sandbox.execute("print(my_var * 2)")
        assert res_var.strip() == "200", f"State persistence failed. Expected '200', got '{res_var}'"
    finally:
        sandbox.close()

def test_sandbox_error_formatting():
    """Verifies that Python traceback exceptions are caught, cleaned, and marked."""
    sandbox = AIMO3Sandbox(timeout=5.0)
    try:
        res = sandbox.execute("print(1 / 0)")
        assert "[ERROR]" in res, "Sandbox error marker was missing."
        assert "ZeroDivisionError" in res, "Traceback did not list division error."
        
        # Check syntax error
        res_syntax = sandbox.execute("if True print('oops')")
        assert "[ERROR]" in res_syntax
        assert "SyntaxError" in res_syntax
    finally:
        sandbox.close()

def test_sandbox_math_pre_imports():
    """Verifies that sympy, numpy, mpmath, and math are pre-imported and configured."""
    sandbox = AIMO3Sandbox(timeout=5.0)
    try:
        # Test Sympy symbolic solving
        res_sp = sandbox.execute("x = sp.Symbol('x'); expr = x**2 - 16; print(sp.solve(expr, x))")
        assert "-4" in res_sp and "4" in res_sp, f"Sympy solve failed: {res_sp}"
        
        # Test Mpmath high-precision configuration
        res_mp = sandbox.execute("print(mpmath.mp.dps)")
        assert res_mp.strip() == "64", f"Mpmath precision expected 64, got '{res_mp}'"
        
        # Test Numpy array arithmetic
        res_np = sandbox.execute("arr = np.array([1, 2, 3]); print(arr.sum())")
        assert res_np.strip() == "6", f"Numpy execution failed: {res_np}"
    finally:
        sandbox.close()

def test_sandbox_execution_timeout():
    """Verifies that slow code blocks are interrupted and return a timeout message."""
    # Initialize sandbox with a short 1-second timeout limit
    sandbox = AIMO3Sandbox(timeout=1.0)
    try:
        # Use a CPU-bound infinite loop which is immediately interruptible on both Windows and Linux.
        # Avoid time.sleep() as OS-level sleeps are non-interruptible on Windows until they finish.
        res = sandbox.execute("while True: pass")
        assert "[ERROR] Execution timed out" in res, f"Timeout was not triggered. Sandbox returned: {res}"
        
        # Ensure the kernel is still responsive after an interruption
        res_revived = sandbox.execute("print('I am alive')")
        assert res_revived.strip() == "I am alive", "Sandbox failed to recover after interrupt."
    finally:
        sandbox.close()

def test_sandbox_reset():
    """Verifies that reset clears variables but keeps pre-imported math libraries."""
    sandbox = AIMO3Sandbox(timeout=5.0)
    try:
        # Define a variable
        sandbox.execute("temp_var = 12345")
        
        # Verify it exists
        res = sandbox.execute("print(temp_var)")
        assert res.strip() == "12345"
        
        # Reset the sandbox namespace
        sandbox.reset()
        
        # Verify the variable is deleted (raises NameError)
        res_after = sandbox.execute("print(temp_var)")
        assert "[ERROR]" in res_after
        assert "NameError" in res_after
        
        # Verify standard math pre-imports still work after reset
        res_math = sandbox.execute("print(math.sqrt(25))")
        assert "5.0" in res_math
    finally:
        sandbox.close()
