"""
Dataset Search Agent

This agent is responsible for searching Kaggle for the most relevant datasets
based on the project domain and keywords identified by the Project Understanding Agent.

The agent:
- Generates search queries from project domain and keywords
- Searches Kaggle for datasets using the official Kaggle API
- Ranks datasets based on relevance, votes, usability, and recency
- Returns the top 5 ranked datasets with scores (0-100)
- Does NOT download any datasets, only searches and ranks
"""

import logging
import os
from typing import List, Dict, Any
from datetime import datetime, timedelta
from pydantic import BaseModel, Field

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetInfo(BaseModel):
    """
    Structured model for complete dataset information from Kaggle.
    
    This model preserves ALL Kaggle metadata to ensure the download agent
    has all required information without needing reconstruction.
    
    Attributes:
        title: The title of the dataset
        owner: The owner/author of the dataset
        owner_slug: The owner's slug (used for constructing dataset_ref)
        dataset_slug: The dataset's slug (used for constructing dataset_ref)
        dataset_ref: The Kaggle dataset reference (owner/dataset-slug)
        url: The URL to the dataset on Kaggle
        description: A brief description of the dataset
        votes: Number of votes/upvotes the dataset has received
        download_count: Number of times the dataset has been downloaded
        usability: Usability rating (1.0 to 10.0)
        size: Size of the dataset in a human-readable format
        last_updated: Date when the dataset was last updated
        score: Final relevance score (0-100)
    """
    
    title: str = Field(description="The title of the dataset")
    owner: str = Field(description="The owner/author of the dataset")
    owner_slug: str = Field(description="The owner's slug")
    dataset_slug: str = Field(description="The dataset's slug")
    dataset_ref: str = Field(description="The Kaggle dataset reference (owner/dataset-slug)")
    url: str = Field(description="The URL to the dataset on Kaggle")
    description: str = Field(description="A brief description of the dataset")
    votes: int = Field(description="Number of votes/upvotes the dataset has received")
    download_count: int = Field(description="Number of times the dataset has been downloaded")
    usability: float = Field(description="Usability rating (1.0 to 10.0)")
    size: str = Field(description="Size of the dataset in a human-readable format")
    last_updated: str = Field(description="Date when the dataset was last updated")
    score: float = Field(description="Final relevance score (0-100)")


class DatasetSearchAgent:
    """
    Agent for searching and ranking datasets on Kaggle.
    
    This agent uses the project domain and keywords to search Kaggle for relevant datasets
    using the official Kaggle API, then ranks them based on multiple factors and returns
    the top 5 candidates.
    """
    
    def __init__(self):
        """
        Initialize the Dataset Search Agent with Kaggle API authentication.
        """
        logger.info("Initializing DatasetSearchAgent")
        
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            self.api = KaggleApi()
            
            # Authenticate with Kaggle API
            # Kaggle API looks for kaggle.json in ~/.kaggle/ or environment variables
            # KAGGLE_USERNAME and KAGGLE_KEY
            try:
                self.api.authenticate()
                logger.info("Kaggle API authenticated successfully")
            except Exception as e:
                logger.error(f"Kaggle API authentication failed: {str(e)}")
                raise Exception(
                    "Kaggle API authentication failed. Please ensure:\n"
                    "1. You have a kaggle.json file in ~/.kaggle/ directory, OR\n"
                    "2. KAGGLE_USERNAME and KAGGLE_KEY environment variables are set, OR\n"
                    "3. You have authenticated using 'kaggle api login -p <path_to_kaggle.json>'\n\n"
                    "Get your Kaggle API credentials from: https://www.kaggle.com/settings"
                )
            
            logger.info("DatasetSearchAgent initialized successfully")
            
        except ImportError:
            logger.error("kaggle package not installed")
            raise ImportError(
                "kaggle package is required for dataset search. "
                "Install it with: pip install kaggle"
            )
    
    def _generate_search_query(self, project_domain: str, keywords: List[str]) -> str:
        """
        Generate a concise, Kaggle-friendly search query from keywords.
        
        Args:
            project_domain: The identified project domain
            keywords: List of extracted keywords
            
        Returns:
            str: A concise search query string for Kaggle
        """
        logger.info(f"Generating search query for domain: {project_domain}")
        logger.info(f"Original keywords: {keywords}")
        
        # Generic words to remove from queries (more aggressive filtering)
        generic_words = {
            'dataset', 'datasets', 'machine learning', 'ml', 'ai', 'artificial intelligence',
            'classification', 'prediction', 'analysis', 'predicting', 'model', 'models',
            'data', 'using', 'based', 'for', 'the', 'a', 'an', 'and', 'or', 'in', 'on',
            'with', 'without', 'through', 'via', 'via', 'by', 'from', 'to',
            'medical', 'clinical', 'health', 'healthcare', 'financial', 'finance',
            'customer', 'student', 'plant', 'animal', 'image', 'text', 'audio'
        }
        
        # Filter keywords: remove generic words and duplicates
        filtered_keywords = []
        seen = set()
        
        for keyword in keywords:
            keyword_lower = keyword.lower().strip()
            
            # Skip if generic word
            if keyword_lower in generic_words:
                continue
            
            # Skip if contains generic word as substring
            if any(generic in keyword_lower for generic in ['dataset', 'data', 'medical', 'clinical']):
                continue
            
            # Skip if already seen (duplicate)
            if keyword_lower in seen:
                continue
            
            # Skip if it's just the project domain
            if keyword_lower == project_domain.lower():
                continue
            
            # Add to filtered list
            filtered_keywords.append(keyword)
            seen.add(keyword_lower)
        
        # Sort by length (shorter, more specific terms first)
        filtered_keywords.sort(key=len)
        
        # Take only the top 1-2 most important keywords
        filtered_keywords = filtered_keywords[:2]
        
        # If no keywords after filtering, use the first original keyword
        if not filtered_keywords:
            filtered_keywords = keywords[:1]
        
        # Build concise query
        query = " ".join([kw.lower() for kw in filtered_keywords])
        
        # If query is still empty, use project domain
        if not query:
            query = project_domain.lower()
        
        logger.info(f"Filtered keywords: {filtered_keywords}")
        logger.info(f"Generated search query: '{query}'")
        
        return query
    
    def _search_kaggle(self, query: str, max_results: int = 20) -> List[Dict[str, Any]]:
        """
        Search Kaggle for datasets matching the query using the official Kaggle API.
        
        Args:
            query: The search query string
            max_results: Maximum number of results to retrieve
            
        Returns:
            List[Dict]: Raw dataset information from Kaggle
        """
        logger.info(f"Searching Kaggle with query: '{query}' (max results: {max_results})")
        
        try:
            # Use Kaggle API to search for datasets
            datasets = list(self.api.dataset_list(search=query, file_type="all"))
            
            # Limit to max_results
            datasets = datasets[:max_results]
            
            logger.info(f"Found {len(datasets)} datasets on Kaggle")
            return datasets
            
        except Exception as e:
            logger.error(f"Failed to search Kaggle: {str(e)}")
            raise Exception(f"Kaggle search failed: {str(e)}")
    
    def _extract_dataset_metadata(self, dataset_ref) -> Dict[str, Any]:
        """
        Extract complete metadata from a Kaggle dataset reference.
        
        This method preserves ALL Kaggle metadata to ensure the download agent
        has all required information without needing reconstruction.
        
        Args:
            dataset_ref: Kaggle dataset reference object
            
        Returns:
            Dict: Complete extracted metadata dictionary
        """
        try:
            # Helper function to try multiple possible field names
            def get_field(field_names, default=None):
                for field_name in field_names:
                    if hasattr(dataset_ref, field_name):
                        value = getattr(dataset_ref, field_name)
                        if value is not None and value != "":
                            return value
                return default
            
            # Extract title - Kaggle uses 'title'
            title = get_field(["title"], "Unknown")
            
            # Extract owner - Kaggle uses 'owner_name'
            owner = get_field(["owner_name", "owner"], "Unknown")
            
            # Extract dataset reference - Kaggle uses 'ref' (format: owner/dataset-slug)
            dataset_ref_val = get_field(["ref"], "")
            
            # Extract URL - Kaggle provides 'url' directly
            url = get_field(["url"], "")
            
            # If URL is empty, construct it from ref
            if not url and dataset_ref_val:
                url = f"https://www.kaggle.com/datasets/{dataset_ref_val}"
            
            # CRITICAL: Ensure dataset_ref is always present
            # If ref is missing, construct it from URL
            if not dataset_ref_val and url:
                # Parse URL to extract owner/dataset-slug
                # URL format: https://www.kaggle.com/datasets/owner/dataset-slug
                if "/datasets/" in url:
                    parts = url.split("/datasets/")
                    if len(parts) > 1:
                        dataset_ref_val = parts[1].split("?")[0]  # Remove query parameters
                        logger.info(f"Constructed dataset_ref from URL: {dataset_ref_val}")
            
            # If still missing, construct from owner and title
            if not dataset_ref_val and owner and title != "Unknown":
                # Create a slug from title
                slug = title.lower().replace(" ", "-").replace("_", "-")
                dataset_ref_val = f"{owner}/{slug}"
                logger.info(f"Constructed dataset_ref from owner and title: {dataset_ref_val}")
            
            # Extract additional metadata fields
            owner_slug = get_field(["owner_slug"], "")
            dataset_slug = get_field(["dataset_slug", "slug"], "")
            download_count = get_field(["download_count", "totalDownloads", "downloads"], 0)
            
            # Extract description - Kaggle uses 'subtitle' or 'description'
            description = get_field(["subtitle", "description"], "")
            
            # Extract votes - Kaggle uses 'vote_count'
            votes = get_field(["vote_count", "totalVotes", "votes"], 0)
            if votes is None:
                votes = 0
            
            # Extract usability rating - Kaggle uses 'usability_rating'
            usability = get_field(["usability_rating", "usabilityRating", "usability"], 5.0)
            if usability is None:
                usability = 5.0
            
            # Extract last updated - Kaggle uses 'last_updated'
            last_updated = get_field(["last_updated"], "")
            if last_updated:
                last_updated = str(last_updated)
            
            # Extract size - Kaggle uses 'total_bytes' (convert to human-readable)
            total_bytes = get_field(["total_bytes", "size"], None)
            if total_bytes:
                # Convert bytes to human-readable format
                total_bytes = int(total_bytes)
                for unit in ['B', 'KB', 'MB', 'GB']:
                    if total_bytes < 1024.0:
                        size = f"{total_bytes:.2f} {unit}"
                        break
                    total_bytes /= 1024.0
                else:
                    size = f"{total_bytes:.2f} TB"
            else:
                size = "Unknown"
            
            # Build complete metadata dictionary
            metadata = {
                "title": title,
                "owner": owner,
                "owner_slug": owner_slug if owner_slug else owner,
                "dataset_slug": dataset_slug,
                "dataset_ref": dataset_ref_val,
                "url": url,
                "description": description,
                "votes": int(votes) if votes else 0,
                "download_count": int(download_count) if download_count else 0,
                "usability": float(usability) if usability else 5.0,
                "last_updated": last_updated,
                "size": size
            }
            
            # Log metadata extraction for debugging
            logger.info(f"Extracted metadata for dataset: {title}")
            logger.info(f"  dataset_ref: {dataset_ref_val}")
            logger.info(f"  owner: {owner}")
            logger.info(f"  url: {url}")
            
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to extract metadata for dataset: {str(e)}")
            logger.error(f"Dataset object type: {type(dataset_ref)}")
            return {
                "title": "Unknown",
                "owner": "Unknown",
                "owner_slug": "Unknown",
                "dataset_slug": "Unknown",
                "dataset_ref": "",
                "url": "",
                "description": "",
                "votes": 0,
                "download_count": 0,
                "usability": 5.0,
                "last_updated": "",
                "size": "Unknown"
            }
    
    def _calculate_relevance_score(
        self,
        dataset: Dict[str, Any],
        keywords: List[str],
        query: str
    ) -> float:
        """
        Calculate a weighted relevance score for a dataset.
        
        Scoring factors (weighted):
        - Relevance (40%): Keyword matching in title/description
        - Popularity (30%): Normalized votes
        - Usability (20%): Kaggle usability rating
        - Recency (10%): Dataset update recency
        
        Args:
            dataset: The dataset information dictionary
            keywords: List of keywords to match against
            query: The original search query
            
        Returns:
            float: Final weighted score between 0 and 100
        """
        # 1. Relevance Score (40%) - Keyword matching
        title_lower = dataset.get("title", "").lower()
        description_lower = dataset.get("description", "").lower()
        
        keyword_matches = 0
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in title_lower or keyword_lower in description_lower:
                keyword_matches += 1
        
        # Normalize relevance to 0-100
        if len(keywords) > 0:
            relevance_score = (keyword_matches / len(keywords)) * 100
        else:
            relevance_score = 50  # Default if no keywords
        
        # 2. Popularity Score (30%) - Normalized votes
        votes = dataset.get("votes", 0)
        # Assume max 5000 votes for normalization (adjust based on typical dataset popularity)
        popularity_score = min((votes / 5000) * 100, 100)
        
        # 3. Usability Score (20%) - Kaggle usability rating
        usability = dataset.get("usability", 5.0)
        # Usability rating is typically 0-10, normalize to 0-100
        usability_score = (usability / 10.0) * 100
        
        # 4. Recency Score (10%) - Dataset update recency
        last_updated_str = dataset.get("last_updated", "")
        if last_updated_str:
            try:
                # Parse the date string
                last_updated = datetime.strptime(last_updated_str, "%Y-%m-%d %H:%M:%S.%f")
                days_old = (datetime.now() - last_updated).days
                
                # Normalize recency to 0-100: newer is better
                # 0-30 days: 100 points
                # 31-90 days: 80 points
                # 91-180 days: 60 points
                # 181-365 days: 40 points
                # 365-730 days: 20 points
                # >730 days: 10 points
                if days_old <= 30:
                    recency_score = 100.0
                elif days_old <= 90:
                    recency_score = 80.0
                elif days_old <= 180:
                    recency_score = 60.0
                elif days_old <= 365:
                    recency_score = 40.0
                elif days_old <= 730:
                    recency_score = 20.0
                else:
                    recency_score = 10.0
            except Exception:
                # If date parsing fails, give a neutral score
                recency_score = 50.0
        else:
            recency_score = 50.0
        
        # Calculate weighted final score
        final_score = (
            0.40 * relevance_score +
            0.30 * popularity_score +
            0.20 * usability_score +
            0.10 * recency_score
        )
        
        # Ensure score is within 0-100 range
        final_score = max(0.0, min(100.0, final_score))
        
        return round(final_score, 2)
    
    def _get_score_breakdown(
        self,
        dataset: Dict[str, Any],
        keywords: List[str],
        query: str
    ) -> Dict[str, float]:
        """
        Get the individual score components for debugging.
        
        Args:
            dataset: The dataset information dictionary
            keywords: List of keywords to match against
            query: The original search query
            
        Returns:
            Dict: Individual score components
        """
        # 1. Relevance Score
        title_lower = dataset.get("title", "").lower()
        description_lower = dataset.get("description", "").lower()
        
        keyword_matches = 0
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in title_lower or keyword_lower in description_lower:
                keyword_matches += 1
        
        if len(keywords) > 0:
            relevance_score = (keyword_matches / len(keywords)) * 100
        else:
            relevance_score = 50
        
        # 2. Popularity Score
        votes = dataset.get("votes", 0)
        popularity_score = min((votes / 5000) * 100, 100)
        
        # 3. Usability Score
        usability = dataset.get("usability", 5.0)
        usability_score = (usability / 10.0) * 100
        
        # 4. Recency Score
        last_updated_str = dataset.get("last_updated", "")
        if last_updated_str:
            try:
                last_updated = datetime.strptime(last_updated_str, "%Y-%m-%d %H:%M:%S.%f")
                days_old = (datetime.now() - last_updated).days
                
                if days_old <= 30:
                    recency_score = 100.0
                elif days_old <= 90:
                    recency_score = 80.0
                elif days_old <= 180:
                    recency_score = 60.0
                elif days_old <= 365:
                    recency_score = 40.0
                elif days_old <= 730:
                    recency_score = 20.0
                else:
                    recency_score = 10.0
            except Exception:
                recency_score = 50.0
        else:
            recency_score = 50.0
        
        return {
            "relevance": round(relevance_score, 2),
            "popularity": round(popularity_score, 2),
            "usability": round(usability_score, 2),
            "recency": round(recency_score, 2)
        }
    
    def _rank_datasets(
        self,
        datasets: List[Any],
        keywords: List[str],
        query: str
    ) -> List[DatasetInfo]:
        """
        Rank datasets based on weighted relevance score and return top results.
        
        Args:
            datasets: List of Kaggle dataset reference objects
            keywords: List of keywords for relevance calculation
            query: The original search query
            
        Returns:
            List[DatasetInfo]: Ranked list of datasets with scores
        """
        logger.info(f"Ranking {len(datasets)} datasets")
        
        scored_datasets = []
        
        for idx, dataset_ref in enumerate(datasets):
            # Extract metadata from Kaggle dataset object
            metadata = self._extract_dataset_metadata(dataset_ref)
            
            # Calculate weighted relevance score
            score = self._calculate_relevance_score(metadata, keywords, query)
            
            # Get score breakdown for debugging
            breakdown = self._get_score_breakdown(metadata, keywords, query)
            
            # Log score breakdown for top 3 datasets
            if idx < 3:
                logger.info(f"Dataset {idx + 1}: {metadata.get('title')}")
                logger.info(f"  Relevance: {breakdown['relevance']} (40%)")
                logger.info(f"  Popularity: {breakdown['popularity']} (30%)")
                logger.info(f"  Usability: {breakdown['usability']} (20%)")
                logger.info(f"  Recency: {breakdown['recency']} (10%)")
                logger.info(f"  Final Score: {score}")
                logger.info("-" * 40)
            
            dataset_info = DatasetInfo(
                title=metadata.get("title", ""),
                owner=metadata.get("owner", ""),
                owner_slug=metadata.get("owner_slug", ""),
                dataset_slug=metadata.get("dataset_slug", ""),
                dataset_ref=metadata.get("dataset_ref", ""),
                url=metadata.get("url", ""),
                description=metadata.get("description", ""),
                votes=metadata.get("votes", 0),
                download_count=metadata.get("download_count", 0),
                usability=metadata.get("usability", 0.0),
                size=metadata.get("size", ""),
                last_updated=metadata.get("last_updated", ""),
                score=score
            )
            
            scored_datasets.append(dataset_info)
        
        # Sort by score descending
        scored_datasets.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"Ranking complete. Top dataset score: {scored_datasets[0].score if scored_datasets else 0}")
        
        return scored_datasets
    
    def search_and_rank(
        self,
        project_domain: str,
        keywords: List[str]
    ) -> List[DatasetInfo]:
        """
        Search Kaggle for datasets and rank them by relevance.
        
        Args:
            project_domain: The identified project domain
            keywords: List of extracted keywords
            
        Returns:
            List[DatasetInfo]: Top 5 ranked datasets
        """
        logger.info("Starting dataset search and ranking")
        logger.info(f"Project domain: {project_domain}")
        logger.info(f"Keywords: {keywords}")
        
        # Generate search query
        query = self._generate_search_query(project_domain, keywords)
        
        # Search Kaggle using official API
        raw_datasets = self._search_kaggle(query, max_results=20)
        
        if not raw_datasets:
            logger.warning("No datasets found on Kaggle")
            return []
        
        # Rank datasets
        ranked_datasets = self._rank_datasets(raw_datasets, keywords, query)
        
        # Return top 5
        top_datasets = ranked_datasets[:5]
        
        logger.info(f"Returning top {len(top_datasets)} datasets")
        return top_datasets


def dataset_search_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the Dataset Search Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, searches Kaggle for relevant datasets, and returns
    the updated state with candidate datasets.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with candidate datasets
        
    Raises:
        Exception: If required state fields are missing or search fails
    """
    logger.info("=" * 80)
    logger.info("Dataset Search Agent - Starting search")
    logger.info("=" * 80)
    
    # Initialize updated_state with the input state
    updated_state = state.copy()
    
    # Initialize logs and errors if not present
    if updated_state.get("logs") is None:
        updated_state["logs"] = []
    if updated_state.get("errors") is None:
        updated_state["errors"] = []
    
    # Check if required fields exist
    if not state.get("project_domain"):
        error_msg = "Project domain not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    if not state.get("keywords"):
        error_msg = "Keywords not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = DatasetSearchAgent()
        
        # Search and rank datasets
        candidate_datasets = agent.search_and_rank(
            project_domain=state["project_domain"],
            keywords=state["keywords"]
        )
        
        # Convert DatasetInfo objects to dictionaries for state storage
        # Preserve ALL metadata fields for download agent
        candidate_datasets_dict = [
            {
                "title": ds.title,
                "owner": ds.owner,
                "owner_slug": ds.owner_slug,
                "dataset_slug": ds.dataset_slug,
                "dataset_ref": ds.dataset_ref,
                "url": ds.url,
                "description": ds.description,
                "votes": ds.votes,
                "download_count": ds.download_count,
                "usability": ds.usability,
                "size": ds.size,
                "last_updated": ds.last_updated,
                "score": ds.score
            }
            for ds in candidate_datasets
        ]
        
        # Update state with search results (Top 5 ranked datasets)
        updated_state["search_results"] = candidate_datasets_dict
        
        # Initialize approval state variables
        updated_state["selected_dataset_index"] = 0
        updated_state["user_approved_dataset"] = None
        
        # Also maintain backward compatibility with candidate_datasets
        updated_state["candidate_datasets"] = candidate_datasets_dict
        
        # Add logs
        updated_state["logs"].append(f"Searching Kaggle for datasets in domain: {state['project_domain']}")
        updated_state["logs"].append(f"Found {len(candidate_datasets)} candidate datasets")
        updated_state["logs"].append(f"Top 5 datasets selected based on relevance score")
        
        logger.info("Dataset Search Agent - Search completed successfully")
        logger.info(f"Found {len(candidate_datasets)} candidate datasets")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Dataset Search Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set candidate_datasets to empty list on failure
        updated_state["candidate_datasets"] = []
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite search failure")
        logger.info("=" * 80)
        
        return updated_state
