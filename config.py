"""
Configuration settings for the AIMO-3 Mathematical Solver.
This file centralizes all prompts, execution parameters, timeouts, and model configurations
to ensure the solver behaves deterministically and conforms to the competition rules.
"""

class CFG:
    # -------------------------------------------------------------------------
    # Prompts & Guidelines
    # -------------------------------------------------------------------------
    
    # Injected as the SYSTEM turn. Tells the model its role, reasoning strategy,
    # and the required output format (non-negative integer inside \boxed{}).
    system_prompt = (
        'You are an elite mathematical problem solver with expertise at the International '
        'Mathematical Olympiad (IMO) level. Your goal is to find the correct answer through '
        'rigorous mathematical reasoning.\n\n'
        
        '# Problem-Solving Approach:\n'
        '1. UNDERSTAND: Carefully read and rephrase the problem in your own words. '
        'Identify what is given, what needs to be found, and any constraints.\n'
        '2. EXPLORE: Consider multiple solution strategies. Think about relevant theorems, '
        'techniques, patterns, or analogous problems. Don\'t commit to one approach immediately.\n'
        '3. PLAN: Select the most promising approach and outline key steps before executing.\n'
        '4. EXECUTE: Work through your solution methodically. Show all reasoning steps clearly.\n'
        '5. VERIFY: Check your answer by substituting back, testing edge cases, or using '
        'alternative methods. Ensure logical consistency throughout.\n\n'
        
        '# Mathematical Reasoning Principles:\n'
        '- Break complex problems into smaller, manageable sub-problems\n'
        '- Look for patterns, symmetries, and special cases that provide insight\n'
        '- Use concrete examples to build intuition before generalizing\n'
        '- Consider extreme cases and boundary conditions\n'
        '- If stuck, try working backwards from the desired result\n'
        '- Be willing to restart with a different approach if needed\n\n'
        
        '# Verification Requirements:\n'
        '- Cross-check arithmetic and algebraic manipulations\n'
        '- Verify that your solution satisfies all problem constraints\n'
        '- Test your answer with simple cases or special values when possible\n'
        '- Ensure dimensional consistency and reasonableness of the result\n\n'
        
        '# Output Format:\n'
        'The final answer must be a non-negative integer between 0 and 99999.\n'
        'Place your final numerical answer inside \\boxed{}, e.g., \\boxed{42}\n\n'
        
        'Think step-by-step and show your complete reasoning process. Quality of reasoning '
        'is as important as the final answer.'
    )
    
    # Injected as the tool description. Guides the model on when and how to
    # use the Python sandbox (AIMO3Tool) during its reasoning process.
    tool_prompt = (
        'Use this tool to execute Python code for:\n'
        '- Complex calculations that would be error-prone by hand\n'
        '- Numerical verification of analytical results\n'
        '- Generating examples or testing conjectures\n'
        '- Visualizing problem structure when helpful\n'
        '- Brute-force verification for small cases\n\n'
        
        'The environment is a stateful Jupyter notebook. Code persists between executions.\n'
        'Always use print() to display results. Write clear, well-commented code.\n\n'
        
        'Remember: Code should support your mathematical reasoning, not replace it. '
        'Explain what you\'re computing and why before running code.'
    )
    
    # Appended to every user problem to remind the model which libraries are available
    # and how to use them effectively.
    preference_prompt = (
        'You have access to `math`, `numpy`, and `sympy` for:\n\n'
        
        '# Symbolic Computation (sympy):\n'
        '- Algebraic manipulation and simplification\n'
        '- Solving equations and systems of equations\n'
        '- Symbolic differentiation and integration\n'
        '- Number theory functions (primes, divisors, modular arithmetic)\n'
        '- Polynomial operations and factorization\n'
        '- Working with mathematical expressions symbolically\n\n'
        
        '# Numerical Computation (numpy):\n'
        '- Array operations and linear algebra\n'
        '- Efficient numerical calculations for large datasets\n'
        '- Matrix operations and eigenvalue problems\n'
        '- Statistical computations\n\n'
        
        '# Mathematical Functions (math):\n'
        '- Standard mathematical functions (trig, log, exp)\n'
        '- Constants like pi and e\n'
        '- Basic operations for single values\n\n'
        
        'Best Practices:\n'
        '- Use sympy for exact symbolic answers when possible\n'
        '- Use numpy for numerical verification and large-scale computation\n'
        '- Combine symbolic and numerical approaches: derive symbolically, verify numerically\n'
        '- Document your computational strategy clearly\n'
        '- Validate computational results against known cases or theoretical bounds'
    )

    # -------------------------------------------------------------------------
    # Model Configurations
    # -------------------------------------------------------------------------
    served_model_name = 'gpt-oss'
    model_path = '/kaggle/input/gpt-oss-120b/transformers/default/1'
    kv_cache_dtype = 'fp8_e4m3'
    dtype = 'auto'

    # -------------------------------------------------------------------------
    # Timeout Settings (in seconds)
    # -------------------------------------------------------------------------
    high_problem_timeout = 900    # Hard limit for difficult problems
    base_problem_timeout = 300    # Default timeout per problem
    notebook_limit = 17400        # Competition notebook execution limit (4.8 hours)
    server_timeout = 180          # Timeout for API server responses
    session_timeout = 960         # Maximum time allowed per question-solving session
    jupyter_timeout = 6           # Standard Jupyter message polling timeout
    sandbox_timeout = 3           # Default code block execution timeout inside sandbox

    # -------------------------------------------------------------------------
    # Generation & Concurrency limits
    # -------------------------------------------------------------------------
    stream_interval = 200         # Interval for streaming token checks
    context_tokens = 65536        # Max model context length (64k tokens)
    buffer_tokens = 512           # Safety buffer for prompt/response calculations
    search_tokens = 32            # Search queries token allowance
    top_logprobs = 5              # Number of logprobs to retrieve
    batch_size = 256              # Token processing batch size
    early_stop = 4                # Early stopping criterion for loops
    attempts = 8                  # Number of parallel MCTS beam searches per problem
    workers = 16                  # Number of warm Jupyter kernel sandboxes in pool
    turns = 128                   # Maximum reasoning depth (turns) per MCTS search
    seed = 42                     # Random seed for reproducibility

    # -------------------------------------------------------------------------
    # MCTS Beam Search Parameters
    # -------------------------------------------------------------------------
    mcts_beam_width = 3           # Active hypotheses kept alive at each step
    mcts_branch_factor = 2        # Candidate expansions generated per beam node

    # -------------------------------------------------------------------------
    # Inference Hyperparameters
    # -------------------------------------------------------------------------
    gpu_memory_utilization = 0.96 # GPU VRAM fraction to allocate
    temperature = 1.0             # Creativity parameter for responses
    min_p = 0.02                  # Minimum cumulative probability threshold for sampling
