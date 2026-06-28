"""
Automated unit tests for the updated MCTS AIMO3Solver logic.
Verifies LaTeX answer extraction and mocks the streaming completion API
to test the parallel Monte Carlo Tree Search (MCTS) beam branching loop.
"""

from unittest.mock import MagicMock
import pytest

from solver import AIMO3Solver

def test_extract_boxed_answer():
    """Verifies regex parser constraints for LaTeX answers."""
    solver = AIMO3Solver()
    
    # 1. Standard valid answers
    assert solver._scan_for_answer("Therefore, we find that x = \\boxed{42}.") == 42
    assert solver._scan_for_answer("Final integer: \\boxed{0}") == 0
    assert solver._scan_for_answer("Is it \\boxed{99999}?") == 99999
    
    # 2. Spaces inside the LaTeX brackets
    assert solver._scan_for_answer("Answer is \\boxed{  123  }") == 123
    
    # 3. Invalid types or bounds
    assert solver._scan_for_answer("The result is \\boxed{-10}.") is None, "Negative integers are out-of-bounds."
    assert solver._scan_for_answer("Result: \\boxed{100000}") is None, "Integer > 99999 is out-of-bounds."
    assert solver._scan_for_answer("Expression: \\boxed{x + 5}") is None, "Sympy algebra in box is not a final integer."
    
    # 4. Multiple boxes (should select the final/last box in response)
    assert solver._scan_for_answer("First we get \\boxed{14}, but substituting yields \\boxed{57}.") == 57


def test_solver_mcts_beam_search_loop():
    """
    Mocks the openai completions stream endpoint to verify that the
    parallel MCTS search, branching factors, token logprobs entropy,
    early stopping, and consensus voting resolve successfully.
    """
    solver = AIMO3Solver()
    
    # Mock completions endpoint
    mock_completions = MagicMock()
    solver.client.completions.create = mock_completions

    # Create dummy choices simulating stream responses
    class MockChoice:
        def __init__(self, text):
            self.text = text
            self.token_ids = [1, 2, 3]  # Dummy Harmony tokens
            self.logprobs = MagicMock(top_logprobs=[{"t1": -0.1, "t2": -0.2}])

    class MockChunk:
        def __init__(self, choice):
            self.choices = [choice]

    # Step 1 stream: Model outputs code requesting math execution
    choice_1 = MockChoice("To find 5+5, let's execute code:\n```python\nprint(5 + 5)\n```")
    chunk_1 = MockChunk(choice_1)
    stream_1 = MagicMock()
    stream_1.__iter__.return_value = [chunk_1]

    # Step 2 stream: Model receives '10' from sandbox and writes boxed result
    choice_2 = MockChoice("Calculation yields 10. Thus, the answer is \\boxed{10}.")
    chunk_2 = MockChunk(choice_2)
    stream_2 = MagicMock()
    stream_2.__iter__.return_value = [chunk_2]

    # Side effects: MCTS loops branch concurrently. We return stream_1 then stream_2.
    mock_completions.side_effect = [stream_1] * 20 + [stream_2] * 20

    # Configure small hyperparameters to run MCTS test quickly
    solver.cfg.attempts = 2
    solver.cfg.mcts_beam_width = 1
    solver.cfg.mcts_branch_factor = 2
    solver.cfg.turns = 3
    solver.cfg.early_stop = 2

    # Solve problem
    result_ans = solver.solve_problem("What is 5 + 5?")
    
    # Verify results
    assert result_ans == 10
    assert mock_completions.call_count > 0
