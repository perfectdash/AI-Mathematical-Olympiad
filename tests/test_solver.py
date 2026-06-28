"""
Automated unit tests for the AIMO3Solver logic.
Verifies LaTeX answer extraction, message dictionary parsing for API payloads,
and mocks LLM chat completions to test the multi-turn sandbox code execution flow.
"""

from unittest.mock import MagicMock, patch
import pytest

from solver import AIMO3Solver
from template import Message, Role

def test_extract_boxed_answer():
    """Verifies regex parser constraints for LaTeX answers."""
    solver = AIMO3Solver()
    
    # 1. Standard valid answers
    assert solver.extract_boxed_answer("Therefore, we find that x = \\boxed{42}.") == 42
    assert solver.extract_boxed_answer("Final integer: \\boxed{0}") == 0
    assert solver.extract_boxed_answer("Is it \\boxed{99999}?") == 99999
    
    # 2. Spaces inside the LaTeX brackets
    assert solver.extract_boxed_answer("Answer is \\boxed{  123  }") == 123
    
    # 3. Invalid types or bounds
    assert solver.extract_boxed_answer("The result is \\boxed{-10}.") is None, "Negative integers are out-of-bounds."
    assert solver.extract_boxed_answer("Result: \\boxed{100000}") is None, "Integer > 99999 is out-of-bounds."
    assert solver.extract_boxed_answer("Expression: \\boxed{x + 5}") is None, "Sympy algebra in box is not a final integer."
    
    # 4. Multiple boxes (should select the final/last box in response)
    assert solver.extract_boxed_answer("First we get \\boxed{14}, but substituting yields \\boxed{57}.") == 57


def test_api_message_formatting():
    """Verifies that internal Message objects format correctly for standard completion payloads."""
    solver = AIMO3Solver()
    
    messages = [
        Message.from_role_and_content(Role.SYSTEM, "You are a helper."),
        Message.from_role_and_content(Role.USER, "Calculate 5+5."),
        Message.from_role_and_content(Role.ASSISTANT, "It is 10.")
    ]
    
    formatted = solver._format_messages_for_api(messages)
    
    assert len(formatted) == 3
    assert formatted[0] == {"role": "system", "content": "You are a helper."}
    assert formatted[1] == {"role": "user", "content": "Calculate 5+5."}
    assert formatted[2] == {"role": "assistant", "content": "It is 10."}


def test_solver_multi_turn_agent_loop():
    """
    Mocks the OpenAI chat completion API and tests the agent's multi-turn
    interaction loop.
    Simulates a case where the LLM requests code execution in Turn 1,
    interprets the sandbox feedback, and returns the boxed answer in Turn 2.
    """
    solver = AIMO3Solver()
    
    # Mock the openai client's chat.completions.create method
    mock_completions = MagicMock()
    solver.client.chat.completions.create = mock_completions
    
    # Turn 1: LLM requests running python code
    turn_1_content = "To solve this, let's write a python code block:\n```python\nprint(12 * 12)\n```"
    mock_choice_1 = MagicMock()
    mock_choice_1.message.content = turn_1_content
    mock_resp_1 = MagicMock()
    mock_resp_1.choices = [mock_choice_1]
    
    # Turn 2: LLM processes the output '144' and returns the boxed answer
    turn_2_content = "The calculation shows 12 * 12 is 144. Thus, the answer is \\boxed{144}."
    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = turn_2_content
    mock_resp_2 = MagicMock()
    mock_resp_2.choices = [mock_choice_2]
    
    # Configure the mock to return Turn 1 then Turn 2
    mock_completions.side_effect = [mock_resp_1, mock_resp_2]
    
    # Run solver on problem
    final_ans = solver.solve_problem("Find 12 squared.")
    
    # Verify results
    assert final_ans == 144
    assert mock_completions.call_count == 2
