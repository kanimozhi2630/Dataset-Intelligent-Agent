"""
Project Understanding Agent
"""

import os
import logging
from typing import List

from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RequestAnalysis(BaseModel):
    project_domain: str = Field(description="Project domain")
    keywords: List[str] = Field(description="Keywords")


class ProjectUnderstandingAgent:

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
    ):

        api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found.")

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )

        self.llm = self.llm.with_structured_output(RequestAnalysis)

    def analyze(self, query: str) -> RequestAnalysis:

        prompt = f"""
You are an AI Dataset Understanding Agent.

Analyse the user's request.

User Request:
{query}

Return:

1. Project Domain
2. Important Keywords
"""

        return self.llm.invoke(prompt)


agent = ProjectUnderstandingAgent()


def project_understanding_node(
    state: DatasetIntelligenceState,
) -> DatasetIntelligenceState:

    logger.info("Running Project Understanding Agent")

    result = agent.analyze(state["user_query"])

    state["project_domain"] = result.project_domain
    state["keywords"] = result.keywords

    if state["logs"] is None:
        state["logs"] = []

    state["logs"].append("Project understanding completed.")

    return state