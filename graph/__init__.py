"""
Graph Package

This package contains the LangGraph workflow definitions and state management
for the Dataset Intelligence Agent.

Modules:
- state.py: Defines the shared TypedDict state that flows through all agents
- workflow.py: Initializes and configures the LangGraph StateGraph

The graph package is responsible for:
- Defining the shared state structure
- Creating the workflow graph
- Managing agent orchestration
- Handling state transitions between agents
"""

from graph.state import DatasetIntelligenceState
from graph.workflow import create_workflow

__all__ = ["DatasetIntelligenceState", "create_workflow"]
