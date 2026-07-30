"""
Dataset Intelligence Agent - Application Entry Point
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv

# ======================================================
# LOAD ENV FIRST (VERY IMPORTANT)
# ======================================================

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise Exception(
        f"GOOGLE_API_KEY not found.\nExpected .env file at:\n{env_path}"
    )

# ======================================================
# IMPORTS AFTER ENV IS LOADED
# ======================================================

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from graph.workflow import create_workflow
from graph.state import DatasetIntelligenceState


MODEL_NAME = "gemini-3.5-flash-lite"
TEMPERATURE = 0.0


def create_llm():
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=TEMPERATURE,
    )


def test_gemini():

    print("=" * 80)
    print("Testing Gemini Connection")
    print("=" * 80)

    llm = create_llm()

    for attempt in range(3):

        try:

            response = llm.invoke(
                [HumanMessage(content="Reply only with OK")]
            )

            print("✅ Gemini Connected")
            print(response.content)
            return

        except Exception as e:

            print(e)

            if attempt < 2:
                print("Retrying...")
                time.sleep(5)
            else:
                raise


def print_state(state):

    print("\n" + "=" * 80)
    print("FINAL STATE")
    print("=" * 80)

    for k, v in state.items():
        print(f"{k}: {v}")


def main():

    print("=" * 80)
    print("DATASET INTELLIGENCE AGENT")
    print("=" * 80)

    print("API Key Loaded")
    print(api_key[:8] + "...")

    test_gemini()

    query = input("\nEnter your request:\n> ").strip()

    if not query:
        print("Query cannot be empty.")
        return

    initial_state = {
        "user_query": query,
        "project_domain": None,
        "keywords": [],
        "candidate_datasets": [],
        "selected_dataset": None,
        "raw_dataset_path": None,
        "cleaned_dataset_path": None,
        "preprocessing_summary": None,
        "eda_summary": None,
        "reports": [],
        "logs": [],
        "errors": [],
    }

    workflow = create_workflow()
    app = workflow.compile()

    final_state = app.invoke(initial_state)

    print("\nWorkflow Finished\n")

    print_state(final_state)


if __name__ == "__main__":
    main()