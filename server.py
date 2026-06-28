"""
Submission and evaluation server interface for the AIMO-3 competition.
Integrates with `kaggle_evaluation.aimo_3_inference_server` for official scoring,
and provides an offline mock runner for local testing and debugging.
Handles clean teardown of background vLLM processes via atexit.
"""

import os
import sys
import gc
import atexit
import logging
from typing import Optional

import polars as pl
from config import CFG
from solver import AIMO3Solver

# Configure logging format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Initialize global solver
solver = AIMO3Solver(CFG)

# Register atexit handler to ensure vLLM and Jupyter kernel subprocesses are always reaped
def cleanup_solver():
    logger.info("Cleaning up background solver processes and Jupyter kernels...")
    try:
        # Call explicit solver cleanup
        solver.__del__()
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")

atexit.register(cleanup_solver)


def predict(id_: pl.DataFrame, question: pl.DataFrame, answer: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    """
    Standard evaluation prediction function.
    Disables garbage collection during problem solving to prevent performance stutter,
    runs the solver, and cleans up memory immediately afterwards.
    
    Args:
        id_ (pl.DataFrame): Polars DataFrame containing problem identifier.
        question (pl.DataFrame): Polars DataFrame containing problem text.
        answer (pl.DataFrame, optional): Ground truth answer DataFrame if available.
        
    Returns:
        pl.DataFrame: DataFrame containing 'id' and 'answer'.
    """
    id_value = id_.item(0)
    question_text = question.item(0)
    
    logger.info(f"Processing evaluation row: ID={id_value}")
    
    # Disable automatic GC to ensure predictable inference speeds
    gc.disable()
    
    try:
        final_answer = solver.solve_problem(question_text)
    except Exception as e:
        logger.error(f"Prediction crash: {e}", exc_info=True)
        final_answer = 0
    finally:
        # Force garbage collection to free CUDA and system memory between problems
        gc.enable()
        gc.collect()
        
    logger.info(f"Generated Prediction: ID={id_value} -> Answer={final_answer}")
    return pl.DataFrame({'id': id_value, 'answer': final_answer})


def main():
    """
    Entrypoint checks if the script is running in Kaggle's evaluation container.
    If true, it serves predictions online. Otherwise, it runs a local CLI interface.
    """
    try:
        import kaggle_evaluation.aimo_3_inference_server
        HAS_KAGGLE_SERVER = True
    except ImportError:
        HAS_KAGGLE_SERVER = False
        logger.warning(
            "kaggle_evaluation package not found. Offline Local CLI mode enabled.\n"
            "This is expected when running outside of Kaggle's submission container."
        )

    if HAS_KAGGLE_SERVER:
        logger.info("Initializing official AIMO-3 Inference Server...")
        inference_server = kaggle_evaluation.aimo_3_inference_server.AIMO3InferenceServer(predict)
        
        if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
            logger.info("Competition rerun environment detected. Serving online predictions...")
            inference_server.serve()
        else:
            logger.info("Competition sandbox detected. Running local gateway test...")
            test_csv_path = '/kaggle/input/ai-mathematical-olympiad-progress-prize-3/test.csv'
            if os.path.exists(test_csv_path):
                inference_server.run_local_gateway((test_csv_path,))
            else:
                logger.error(f"Default competition test file not found at: {test_csv_path}")
    else:
        # Local CLI execution for developer verification
        print("====================================================================")
        print(" AIMO-3 Mathematical Solver - Local CLI Mode")
        print("====================================================================")
        print("Choose an option:")
        print("  1. Solve a single question via console input.")
        print("  2. Solve questions from a local CSV file.")
        print("  3. Exit.")
        
        choice = input("Enter option (1/2/3): ").strip()
        
        if choice == "1":
            question = input("\nEnter your math question:\n> ").strip()
            if question:
                print("\nThinking and executing code...")
                ans = solver.solve_problem(question)
                print(f"\nFinal Extracted Solution: {ans}")
        elif choice == "2":
            csv_path = input("\nEnter path to CSV file:\n> ").strip()
            if not os.path.exists(csv_path):
                print(f"Error: file not found at '{csv_path}'")
                return
            
            try:
                # Load CSV
                df = pl.read_csv(csv_path)
                # Verify columns exist
                if "id" not in df.columns or "problem" not in df.columns:
                    if "question" in df.columns:
                        df = df.rename({"question": "problem"})
                    else:
                        print("Error: CSV must contain 'id' and 'problem' (or 'question') columns.")
                        return
                
                results = []
                for row in df.iter_rows(named=True):
                    id_df = pl.DataFrame({"id": [row["id"]]})
                    prob_df = pl.DataFrame({"problem": [row["problem"]]})
                    pred_df = predict(id_df, prob_df)
                    results.append(pred_df)
                
                final_df = pl.concat(results)
                print("\nPredictions Output:")
                print(final_df)
                
                output_csv = "submission.csv"
                final_df.write_csv(output_csv)
                print(f"\nPredictions successfully written to: {output_csv}")
            except Exception as e:
                print(f"Failed to process CSV: {e}")
        else:
            print("Exiting.")

if __name__ == '__main__':
    main()
