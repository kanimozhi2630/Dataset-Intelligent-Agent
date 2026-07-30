"""
LangGraph Workflow Initialization

This module initializes the LangGraph StateGraph that will orchestrate
the multi-agent workflow for the Dataset Intelligence Agent.

The workflow is designed to be easily extensible - new agents can be
added as nodes to the graph without modifying the core structure.
The graph uses a shared state (defined in state.py) that flows through
all nodes, enabling agents to collaborate and share information.

Current workflow:
START -> Project Understanding -> Dataset Search -> Dataset Approval (Human-in-the-Loop) -> Dataset Download -> Data Cleaning -> EDA Planner -> EDA Execution -> Data Preprocessing -> Dataset Packaging -> Report Generation -> END
"""

import logging

from langgraph.graph import StateGraph, END

from graph.state import DatasetIntelligenceState
from agents.project_understanding import project_understanding_node
from agents.dataset_search import dataset_search_node
from agents.dataset_approval import dataset_approval_node
from agents.dataset_download import dataset_download_node
from agents.data_cleaning import data_cleaning_node
from agents.eda_planner import eda_planner_node
from agents.eda_execution import eda_execution_node
from agents.data_preprocessing import data_preprocessing_node
from agents.dataset_packaging import dataset_packaging_node
from agents.report_generation import report_generation_node

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_workflow() -> StateGraph:
    """
    Create and initialize the LangGraph StateGraph with registered nodes.
    
    This function creates a StateGraph instance using the shared
    DatasetIntelligenceState, registers the Project Understanding,
    Dataset Search, Dataset Approval, Dataset Download, Data Cleaning,
    EDA Planner, EDA Execution, Data Preprocessing, Dataset Packaging,
    and Report Generation agents as nodes, and configures the workflow flow
    from START to END with conditional routing for human-in-the-loop approval.
    
    Returns:
        StateGraph: A configured LangGraph StateGraph with the
                    Project Understanding, Dataset Search, Dataset Approval,
                    Dataset Download, Data Cleaning, EDA Planner, EDA Execution,
                    Data Preprocessing, Dataset Packaging, and Report Generation
                    agents registered.
    
    Current Workflow:
        START -> Project Understanding -> Dataset Search -> Dataset Approval (Human-in-the-Loop) -> Dataset Download -> Data Cleaning -> EDA Planner -> EDA Execution -> Data Preprocessing -> Dataset Packaging -> Report Generation -> END
    
    Conditional Routing:
        - Dataset Approval -> Dataset Download (if user approves)
        - Dataset Approval -> Dataset Approval (if user rejects, show next dataset)
        - Dataset Approval -> END (if all datasets rejected)
    
    Note:
        - Additional nodes can be added using workflow.add_node()
        - Additional edges can be added using workflow.add_edge()
        - Conditional edges can be added using workflow.add_conditional_edges()
    """
    # Create a StateGraph with the shared state definition
    workflow = StateGraph(DatasetIntelligenceState)
    
    # Register the Project Understanding agent as a node
    workflow.add_node("project_understanding", project_understanding_node)
    
    # Register the Dataset Search agent as a node
    workflow.add_node("dataset_search", dataset_search_node)
    
    # Register the Dataset Approval agent as a node (Human-in-the-Loop)
    workflow.add_node("dataset_approval", dataset_approval_node)
    
    # Register the Dataset Download agent as a node
    workflow.add_node("dataset_download", dataset_download_node)
    
    # Register the Data Cleaning agent as a node
    workflow.add_node("data_cleaning", data_cleaning_node)
    
    # Register the EDA Planner agent as a node
    workflow.add_node("eda_planner", eda_planner_node)
    
    # Register the EDA Execution agent as a node
    workflow.add_node("eda_execution", eda_execution_node)
    
    # Register the Data Preprocessing agent as a node
    workflow.add_node("data_preprocessing", data_preprocessing_node)
    
    # Register the Dataset Packaging agent as a node
    workflow.add_node("dataset_packaging", dataset_packaging_node)
    
    # Register the Report Generation agent as a node
    workflow.add_node("report_generation", report_generation_node)
    
    # Set the entry point to the Project Understanding node
    workflow.set_entry_point("project_understanding")
    
    # Connect Project Understanding to Dataset Search
    workflow.add_edge("project_understanding", "dataset_search")
    
    # Connect Dataset Search to Dataset Approval
    workflow.add_edge("dataset_search", "dataset_approval")
    
    # Add conditional routing for Dataset Approval
    # If user approves -> go to Dataset Download
    # If user rejects -> go back to Dataset Approval (increment index)
    # If all datasets rejected -> go to END
    workflow.add_conditional_edges(
        "dataset_approval",
        route_approval_decision,
        {
            "approved": "dataset_download",
            "rejected": "dataset_approval",
            "all_rejected": END
        }
    )
    
    # Connect Dataset Download to Data Cleaning
    workflow.add_edge("dataset_download", "data_cleaning")
    
    # Connect Data Cleaning to EDA Planner
    workflow.add_edge("data_cleaning", "eda_planner")
    
    # Connect EDA Planner to EDA Execution
    workflow.add_edge("eda_planner", "eda_execution")
    
    # Connect EDA Execution to Data Preprocessing
    workflow.add_edge("eda_execution", "data_preprocessing")
    
    # Connect Data Preprocessing to Dataset Packaging
    workflow.add_edge("data_preprocessing", "dataset_packaging")
    
    # Connect Dataset Packaging to Report Generation
    workflow.add_edge("dataset_packaging", "report_generation")
    
    # Connect Report Generation to END
    workflow.add_edge("report_generation", END)
    
    return workflow


def route_approval_decision(state: DatasetIntelligenceState) -> str:
    """
    Route the workflow based on user approval decision.
    
    This function determines the next node after Dataset Approval based on:
    - If user approved the dataset -> proceed to download
    - If user rejected and more datasets available -> show next dataset
    - If user rejected all datasets -> end workflow
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        str: The next node name ("approved", "rejected", or "all_rejected")
    """
    user_approved = state.get("user_approved_dataset")
    search_results = state.get("search_results", [])
    current_index = state.get("selected_dataset_index", 0)
    
    # If user approved, proceed to download
    if user_approved:
        logger.info("User approved dataset -> proceeding to download")
        return "approved"
    
    # If user rejected, check if there are more datasets to show
    if search_results and current_index < len(search_results) - 1:
        # Increment index for next dataset
        logger.info(f"User rejected dataset {current_index + 1}, showing next dataset")
        # Note: The index increment will be handled in the approval node
        return "rejected"
    
    # All datasets rejected
    logger.info("User rejected all datasets -> ending workflow")
    return "all_rejected"


# Export the workflow creation function for use in app.py or other modules
__all__ = ["create_workflow"]
