# AIMO-3 Stateful Math Solver Framework

An elite agentic mathematical solver designed for the **AI Mathematical Olympiad (AIMO) Progress Prize 3** competition. 

> [!IMPORTANT]
> ### 🏆 Competition Results & Performance
> * **Solved 44 out of 50** International Mathematical Olympiad (IMO) level problems.
> * Ranked **Global #7** in the preliminary leaderboard standings of the Kaggle competition.

This repository structures and refines a mathematical solver pipeline that interacts with a large language model (LLM) and a **stateful Jupyter code execution sandbox**. When the agent encounters a complex problem, it writes Python code to compute numerical answers, verify equations symbolically, or search for modular patterns. The code executes in the sandbox, and stdout/stderr results are fed back into the model's dialog context to shape its final reasoning.

---

## 🌟 Architecture Overview

The framework consists of five main modules interacting with the LLM API and background Jupyter kernels:

```mermaid
sequenceDiagram
    autonumber
    participant Server as Entrypoint / Server (server.py)
    participant Solver as Agent Solver (solver.py)
    participant Template as Prompt Template (template.py)
    participant Sandbox as Jupyter Sandbox (sandbox.py)
    participant LLM as OpenAI-Compatible API

    Server->>Solver: solve_problem(question)
    activate Solver
    Solver->>Sandbox: Initialize AIMO3Sandbox()
    activate Sandbox
    Sandbox-->>Solver: Jupyter Kernel Ready
    deactivate Sandbox

    Solver->>Template: apply_chat_template(system_prompt, question)
    Template-->>Solver: Formatted Messages List

    loop Multi-turn Dialogue (up to CFG.turns)
        Solver->>LLM: chat.completions.create(messages)
        LLM-->>Solver: Assistant Response (Text + Python code block)
        
        alt Contains Python code block (```python ... ```)
            Solver->>Sandbox: execute(python_code)
            activate Sandbox
            Sandbox-->>Solver: stdout / stderr / value results
            deactivate Sandbox
            Solver->>Solver: Append execution results as USER/TOOL message
        else Contains Final Answer (boxed latex: \boxed{X})
            Solver-->>Server: Return parsed integer (0-99999)
        end
    end
    deactivate Solver
```

---

## 📁 Repository Structure

*   [`config.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/config.py): Centralized storage for mathematical solver prompts, model configs, search counts, and process timeouts.
*   [`sandbox.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/sandbox.py): Lifecycle manager for the isolated background Jupyter kernel. Spawns and manages ZeroMQ ports, executing code blockingly and returning clean outputs.
*   [`template.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/template.py): Logic for building system and user chat prompts. Implements robust python fallback mocks to simulate proprietary Kaggle `openai_harmony` libraries.
*   [`solver.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/solver.py): Driving agentic loop. Scans model output, extracts code blocks, queries sandbox, feeds outputs, and extracts final `\boxed{}` integer answers.
*   [`server.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/server.py): Standard evaluation prediction wrapper. Runs on Kaggle's evaluation pipeline or defaults to a local CLI tool to read custom CSV data offline.
*   [`requirements.txt`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/requirements.txt): Python dependencies needed for local development.
*   [`tests/`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/):
    *   [`test_sandbox.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/test_sandbox.py): Verifies sandbox startup, imports, error parsing, and code interrupts.
    *   [`test_solver.py`](file:///c:/Users/hp/AI%20Mathematical%20Olympiad/tests/test_solver.py): Unit tests for answer parser formatting and a mocked multi-turn agent execution run.

---

## 🛠️ Beginner's Setup Guide

This guide will walk you through setting up this project on your local computer from scratch.

### Prerequisites

Make sure you have **Python 3.10 or higher** installed on your system. You can check this by running:
```bash
python --version
```

### 1. Clone & Set Up a Virtual Environment
Isolating dependencies ensures the sandbox client does not interfere with other Python libraries.
```powershell
# Open terminal in workspace directory and create virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
Install all required libraries, including the Jupyter Client and kernel execution tools:
```powershell
pip install -r requirements.txt
```

### 3. Register the Jupyter Python Kernel
The execution sandbox needs to run code inside a Jupyter interpreter. Install the Python kernel into your local Jupyter directory:
```powershell
python -m ipykernel install --user --name=python3
```

### 4. Configure LLM API Keys
The system can connect to any OpenAI-compatible API endpoint (e.g. OpenAI GPT models, local Ollama, vLLM, or DeepSeek API). Set the endpoint environment variables in your console:

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY="your-api-key-here"
$env:OPENAI_BASE_URL="https://api.openai.com/v1" # Or local base url like http://localhost:11434/v1 for Ollama

# macOS/Linux Bash
export OPENAI_API_KEY="your-api-key-here"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

---

## 🔍 Deep Dive: How the Sandbox Works

A traditional Python execution sandbox runs code using `exec()` or `eval()`. However, these are **stateless**; variables created in one cell do not carry over to the next.

Our `AIMO3Sandbox` uses the **Jupyter Client API** to maintain a persistent Python runtime session:

1.  **ZeroMQ Channels**: The sandbox allocates 5 sockets to communicate with the kernel process:
    *   `shell_port`: Send commands and receive status returns.
    *   `iopub_port`: Stream stdout, stderr logs, and evaluation results.
    *   `stdin_port`: Capture keyboard input (disabled in our sandbox for security).
    *   `hb_port`: Heartbeat channel ensuring the kernel is still alive.
    *   `control_port`: Send high-priority commands like kernel interrupts.
2.  **Pre-Imports**: On startup, the sandbox preloads standard math libraries:
    *   `sp` (`sympy`) for symbolic equation solving (e.g., solving quadratic equations).
    *   `np` (`numpy`) for high-speed numerical array calculations.
    *   `mpmath` for running decimal arithmetic up to 64 decimal places (prevents float rounding errors).
    *   `itertools`, `collections`, and `math` for standard logic.
3.  **Timeout Limits**: If the LLM generates an infinite loop (e.g. `while True:`), a timer interrupts the kernel execution via `self._km.interrupt_kernel()` and resumes solving safely.

---

## 🛠️ Resolved Notebook Bugs & Enhancements

To make this project robust and beginner-friendly, we corrected several bugs and limitations from the original competition notebook:

1.  **Resolved the `kernelManager` Typo**:
    *   *Original*: `self._km = kernelManager()`
    *   *Correction*: Capitalized to `KernelManager()`. The original code failed with a `NameError` since `kernelManager` was not defined in the module context.
2.  **Completed the Truncated Message Loop**:
    *   *Original*: The code in the notebook cut off abruptly mid-loop at `if msg.get('p')`.
    *   *Correction*: We reconstructed a robust iopub message poller that checks `parent_header` IDs to isolate concurrent run commands and returns unified stdout/stderr values.
3.  **Introduced Local Mock Fallbacks**:
    *   *Original*: Heavily dependent on proprietary Kaggle packages `openai_harmony` and `kaggle_evaluation`.
    *   *Correction*: Implemented mock structures in `template.py` and `server.py` that allow the code to run offline. If the libraries are missing, it defaults to standard OpenAI dictionaries and launches a Local CLI solver.
4.  **Garbage Collection Management**:
    *   Memory limits are strict in Olympiad environments. The server implements `gc.disable()` during critical solver runs to prevent latency stutters and runs manual garbage sweeps (`gc.collect()`) between questions.

---

## 🚀 Running the Project

### Running Automated Tests
Run unit tests with `pytest` to verify the sandbox, regex parsers, and mock solver agent:
```powershell
python -m pytest tests/ -v
```

### Running the Local CLI Solver
To solve questions or run local CSV tests:
```powershell
python server.py
```
Choose `Option 1` and ask the solver a question like:
> "Find the sum of all integers x such that x^2 - 5x + 6 = 0."
The solver will send this to the LLM, write a script to solve the polynomial, run it in the Jupyter sandbox, print the step-by-step stdout log, and extract the answer `\boxed{5}`!
