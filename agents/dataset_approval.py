"""
Dataset Approval Agent

This agent is responsible for presenting datasets to the user for approval
before downloading. It implements a human-in-the-loop workflow where the user
can review and approve or reject datasets from the search results.

The agent:
- Presents the currently selected dataset with key information
- Displays dataset details (title, owner, description, usability, votes, size, etc.)
- Waits for user input (YES/NO)
- Routes execution based on user response
- Allows cycling through multiple datasets until user approves one
- Designed to work with both terminal and future web frontend interfaces
"""

import logging
from typing import Dict, Any, Optional

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetApprovalAgent:
    """
    Agent for human-in-the-loop dataset approval.
    
    This agent presents datasets to the user for approval before downloading,
    allowing the user to review and select the most appropriate dataset from
    the ranked search results.
    """
    
    def __init__(self):
        """
        Initialize the Dataset Approval Agent.
        """
        logger.info("Initializing DatasetApprovalAgent")
        logger.info("DatasetApprovalAgent initialized successfully")
    
    def _format_dataset_display(self, dataset: Dict[str, Any], index: int, total: int) -> str:
        """
        Format dataset information for display to the user.
        
        Args:
            dataset: The dataset information dictionary
            index: Current dataset index (1-based for display)
            total: Total number of datasets available
            
        Returns:
            str: Formatted dataset display string
        """
        display_lines = []
        display_lines.append("=" * 60)
        display_lines.append(f"Dataset {index} of {total}")
        display_lines.append("=" * 60)
        display_lines.append("")
        display_lines.append(f"Dataset Name: {dataset.get('title', 'Unknown')}")
        display_lines.append(f"Owner: {dataset.get('owner', 'Unknown')}")
        display_lines.append(f"Usability Score: {dataset.get('usability', 0)}/10")
        display_lines.append(f"Votes: {dataset.get('votes', 0)}")
        display_lines.append(f"Dataset Size: {dataset.get('size', 'Unknown')}")
        display_lines.append(f"Relevance Score: {dataset.get('score', 0)}/100")
        display_lines.append("")
        display_lines.append(f"Description:")
        display_lines.append(f"{dataset.get('description', 'No description available')}")
        display_lines.append("")
        display_lines.append(f"Source URL: {dataset.get('url', 'Unknown')}")
        display_lines.append("")
        display_lines.append("-" * 60)
        display_lines.append("")
        
        return "\n".join(display_lines)
    
    def _get_user_approval_terminal(self, dataset: Dict[str, Any], index: int, total: int) -> bool:
        """
        Get user approval via terminal input.
        
        Args:
            dataset: The dataset information dictionary
            index: Current dataset index (1-based for display)
            total: Total number of datasets available
            
        Returns:
            bool: True if user approves, False if user rejects
        """
        # Display dataset information
        print(self._format_dataset_display(dataset, index, total))
        
        # Ask for user input
        print("Would you like to download this dataset?")
        print("")
        print("Type:")
        print("  YES  - to download this dataset")
        print("  NO   - to see the next dataset")
        print("")
        
        while True:
            try:
                user_input = input("Your choice (yes/no): ").strip().lower()
                
                if user_input in ['yes', 'y']:
                    logger.info(f"User approved dataset: {dataset.get('title')}")
                    return True
                elif user_input in ['no', 'n']:
                    logger.info(f"User rejected dataset: {dataset.get('title')}")
                    return False
                else:
                    print("Invalid input. Please type 'yes' or 'no'.")
                    
            except (EOFError, KeyboardInterrupt):
                # Handle Ctrl+C or Ctrl+D gracefully
                logger.warning("User interrupted the approval process")
                print("\nApproval process interrupted by user.")
                return False
            except Exception as e:
                logger.error(f"Error reading user input: {str(e)}")
                print("Error reading input. Please try again.")
    
    def get_user_approval(
        self,
        dataset: Dict[str, Any],
        index: int,
        total: int,
        approval_source: str = "terminal"
    ) -> bool:
        """
        Get user approval for a dataset.
        
        This method is designed to be UI-agnostic. The approval_source parameter
        determines how user input is obtained, allowing for future integration
        with web frontends.
        
        Args:
            dataset: The dataset information dictionary
            index: Current dataset index (1-based for display)
            total: Total number of datasets available
            approval_source: Source of approval input ("terminal" or "api")
            
        Returns:
            bool: True if user approves, False if user rejects
            
        Raises:
            ValueError: If approval_source is not supported
        """
        logger.info(f"Requesting user approval for dataset {index} of {total}")
        logger.info(f"Dataset: {dataset.get('title')}")
        logger.info(f"Approval source: {approval_source}")
        
        if approval_source == "terminal":
            return self._get_user_approval_terminal(dataset, index, total)
        elif approval_source == "api":
            # Future: API-based approval for web frontend
            # This would be implemented when connecting to a web interface
            logger.info("API-based approval not yet implemented, defaulting to terminal")
            return self._get_user_approval_terminal(dataset, index, total)
        else:
            raise ValueError(f"Unsupported approval source: {approval_source}")
    
    def process_approval(
        self,
        search_results: Optional[list],
        selected_dataset_index: int,
        approval_source: str = "terminal"
    ) -> Dict[str, Any]:
        """
        Process the approval workflow for the current dataset.
        
        Args:
            search_results: List of search results (datasets)
            selected_dataset_index: Current dataset index (0-based)
            approval_source: Source of approval input ("terminal" or "api")
            
        Returns:
            Dict: Dictionary containing approval results and updated index
        """
        logger.info("=" * 80)
        logger.info("Dataset Approval Agent - Starting approval process")
        logger.info("=" * 80)
        
        # Validate inputs
        if not search_results or len(search_results) == 0:
            error_msg = "No search results available for approval"
            logger.error(error_msg)
            return {
                "approved": False,
                "selected_dataset_index": selected_dataset_index,
                "selected_dataset": None,
                "error": error_msg
            }
        
        if selected_dataset_index >= len(search_results):
            error_msg = f"Dataset index {selected_dataset_index} out of range (total: {len(search_results)})"
            logger.error(error_msg)
            return {
                "approved": False,
                "selected_dataset_index": selected_dataset_index,
                "selected_dataset": None,
                "error": error_msg
            }
        
        # Get current dataset
        current_dataset = search_results[selected_dataset_index]
        
        # Request user approval
        approved = self.get_user_approval(
            dataset=current_dataset,
            index=selected_dataset_index + 1,  # Convert to 1-based for display
            total=len(search_results),
            approval_source=approval_source
        )
        
        result = {
            "approved": approved,
            "selected_dataset_index": selected_dataset_index,
            "selected_dataset": current_dataset if approved else None,
            "error": None
        }
        
        logger.info(f"Approval result: {'APPROVED' if approved else 'REJECTED'}")
        logger.info("=" * 80)
        
        return result


def dataset_approval_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the Dataset Approval Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, presents the current dataset to the user for approval,
    and returns the updated state with approval decision.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with approval decision
        
    Raises:
        Exception: If required state fields are missing or approval fails
    """
    logger.info("=" * 80)
    logger.info("Dataset Approval Agent - Starting approval node")
    logger.info("=" * 80)
    
    # Initialize updated_state with the input state
    updated_state = state.copy()
    
    # Initialize logs and errors if not present
    if updated_state.get("logs") is None:
        updated_state["logs"] = []
    if updated_state.get("errors") is None:
        updated_state["errors"] = []
    
    # Check if required fields exist
    if not state.get("search_results"):
        error_msg = "Search results not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    if state.get("selected_dataset_index") is None:
        error_msg = "Selected dataset index not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = DatasetApprovalAgent()
        
        # Process approval
        approval_result = agent.process_approval(
            search_results=state["search_results"],
            selected_dataset_index=state["selected_dataset_index"],
            approval_source="terminal"  # Can be changed to "api" for web frontend
        )
        
        # Update state based on approval result
        if approval_result["error"]:
            error_msg = approval_result["error"]
            logger.error(error_msg)
            updated_state["errors"].append(error_msg)
            updated_state["user_approved_dataset"] = False
            updated_state["selected_dataset"] = None
        elif approval_result["approved"]:
            # User approved the dataset
            updated_state["user_approved_dataset"] = True
            updated_state["selected_dataset"] = approval_result["selected_dataset"]
            updated_state["logs"].append(f"User approved dataset: {approval_result['selected_dataset'].get('title')}")
        else:
            # User rejected the dataset - increment index for next dataset
            updated_state["user_approved_dataset"] = False
            updated_state["selected_dataset"] = None
            updated_state["selected_dataset_index"] = state["selected_dataset_index"] + 1
            updated_state["logs"].append(f"User rejected dataset {state['selected_dataset_index'] + 1}")
            updated_state["logs"].append(f"Moving to dataset {state['selected_dataset_index'] + 2}")
        
        logger.info("Dataset Approval Agent - Approval node completed successfully")
        logger.info(f"User approved: {updated_state['user_approved_dataset']}")
        logger.info(f"Current dataset index: {updated_state['selected_dataset_index']}")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Dataset Approval Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set approval to False on failure
        updated_state["user_approved_dataset"] = False
        updated_state["selected_dataset"] = None
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite approval failure")
        logger.info("=" * 80)
        
        return updated_state
