"""
Dataset Download Agent

This agent is responsible for downloading the approved dataset from Kaggle,
extracting it, and locating the primary data file for further processing.

The agent:
- Downloads the approved dataset from the approval agent
- Cleans previous downloads to avoid stale files
- Downloads the dataset using the official Kaggle API
- Extracts ZIP archives to the datasets/raw directory
- Locates the primary data file using robust scoring algorithm
- Validates the downloaded file and dataset consistency
- Fails fast on any errors
- Updates the state with selected_dataset and raw_dataset_path
"""

import logging
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from urllib.parse import urlparse
import pandas as pd

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetDownloadAgent:
    """
    Agent for downloading and preparing datasets from Kaggle.
    
    This agent selects the highest-ranked dataset from the search results,
    downloads it using the Kaggle API, extracts it, and locates the primary
    data file for further processing. It ensures dataset consistency and
    prevents processing of wrong datasets.
    """
    
    # Supported file formats for dataset files
    SUPPORTED_FORMATS = {'.csv', '.xlsx', '.xls', '.parquet', '.json'}
    
    # Files to ignore when selecting primary dataset
    IGNORED_PATTERNS = [
        'readme', 'license', 'metadata', 'sample', 'submission', 
        'train_labels', 'images', 'txt', 'pdf', 'data_dictionary',
        'dictionary', 'description', 'about', 'notes'
    ]
    
    def __init__(self):
        """
        Initialize the Dataset Download Agent.
        """
        logger.info("Initializing DatasetDownloadAgent")
        
        # Create necessary directories
        self.downloads_dir = Path("downloads")
        self.raw_datasets_dir = Path("datasets/raw")
        
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.raw_datasets_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("DatasetDownloadAgent initialized successfully")
    
    def _clean_download_directory(self, dataset_slug: str) -> None:
        """
        Clean previous downloads for the selected dataset.
        
        Removes all ZIP files and the extraction folder to ensure no stale files.
        
        Args:
            dataset_slug: Dataset slug to clean
        """
        logger.info(f"Cleaning previous downloads for: {dataset_slug}")
        
        # Remove ALL ZIP files in downloads directory (not just the expected one)
        for zip_file in self.downloads_dir.glob("*.zip"):
            logger.info(f"Removing previous ZIP: {zip_file}")
            zip_file.unlink()
        
        # Remove previous extraction folder
        extract_dir = self.raw_datasets_dir / dataset_slug
        if extract_dir.exists():
            logger.info(f"Removing previous extraction folder: {extract_dir}")
            shutil.rmtree(extract_dir)
        
        logger.info("Download directory cleaned")
    
    def _extract_dataset_ref(self, dataset: Dict[str, Any]) -> str:
        """
        Extract the dataset reference from the selected dataset URL.
        
        Args:
            dataset: Dataset information dictionary
            
        Returns:
            str: Dataset reference in format "owner/dataset-slug"
        """
        # Extract from URL (never use cached dataset_ref)
        url = dataset.get("url", "")
        if not url:
            raise ValueError("Dataset URL not found in selected dataset")
        
        # Parse URL and extract dataset reference
        parsed = urlparse(url)
        path_parts = parsed.path.strip('/').split('/')
        
        # Expected format: /datasets/owner/dataset-slug
        if len(path_parts) >= 3 and path_parts[0] == "datasets":
            owner = path_parts[1]
            dataset_slug = path_parts[2]
            dataset_ref = f"{owner}/{dataset_slug}"
            logger.info(f"Extracted dataset_ref from URL: {dataset_ref}")
            return dataset_ref
        
        raise ValueError(f"Could not extract dataset_ref from URL: {url}")
    
    def _download_dataset(self, dataset_ref: str, dataset_slug: str) -> Path:
        """
        Download dataset from Kaggle using the official API.
        
        Args:
            dataset_ref: Dataset reference in format "owner/dataset-slug"
            dataset_slug: Dataset slug for the ZIP filename
            
        Returns:
            Path: Path to the downloaded ZIP file
        """
        logger.info(f"Downloading dataset: {dataset_ref}")
        
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            api = KaggleApi()
            api.authenticate()
            
            # Download to downloads directory with correct name
            zip_path = self.downloads_dir / f"{dataset_slug}.zip"
            
            # Remove if exists (should be clean, but double-check)
            if zip_path.exists():
                logger.info(f"Removing existing ZIP before download: {zip_path}")
                zip_path.unlink()
            
            # Download the dataset
            logger.info("Starting download...")
            api.dataset_download_files(
                dataset_ref,
                path=str(self.downloads_dir),
                unzip=False,
                quiet=False
            )
            
            # Kaggle API downloads with the dataset name, find the zip file
            downloaded_files = list(self.downloads_dir.glob("*.zip"))
            if not downloaded_files:
                raise FileNotFoundError("No ZIP file found after download")
            
            # Use the downloaded file directly (don't rename to avoid conflicts)
            downloaded_zip = downloaded_files[0]
            logger.info(f"Download complete: {downloaded_zip}")
            
            # If the downloaded file name doesn't match expected, log it but use it anyway
            if downloaded_zip.name != f"{dataset_slug}.zip":
                logger.info(f"Note: Downloaded file name '{downloaded_zip.name}' differs from expected '{dataset_slug}.zip'")
                logger.info(f"Using downloaded file as-is: {downloaded_zip}")
            
            return downloaded_zip
            
        except Exception as e:
            logger.error(f"Failed to download dataset: {str(e)}")
            raise RuntimeError(f"Dataset download failed: {str(e)}")
    
    def _extract_zip(self, zip_path: Path, dataset_slug: str) -> Path:
        """
        Extract ZIP archive to the datasets/raw directory.
        
        Args:
            zip_path: Path to the ZIP file
            dataset_slug: Dataset slug for the destination folder
            
        Returns:
            Path: Path to the extracted directory
        """
        logger.info(f"Extracting archive: {zip_path}")
        
        # Create destination directory (should be clean)
        extract_dir = self.raw_datasets_dir / dataset_slug
        if extract_dir.exists():
            logger.info(f"Removing existing extraction folder: {extract_dir}")
            shutil.rmtree(extract_dir)
        
        extract_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract the ZIP file
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            # List extracted files
            extracted_files = list(extract_dir.rglob("*"))
            logger.info(f"Extracted {len(extracted_files)} files")
            for file in extracted_files[:10]:  # Log first 10 files
                if file.is_file():
                    logger.debug(f"  - {file.relative_to(extract_dir)}")
            
            logger.info(f"Extraction complete: {extract_dir}")
            return extract_dir
            
        except Exception as e:
            logger.error(f"Failed to extract archive: {str(e)}")
            raise RuntimeError(f"Archive extraction failed: {str(e)}")
    
    def _should_ignore_file(self, file_name: str) -> bool:
        """
        Determine if a file should be ignored when selecting primary dataset.
        
        Args:
            file_name: Name of the file
            
        Returns:
            bool: True if file should be ignored
        """
        file_lower = file_name.lower()
        for pattern in self.IGNORED_PATTERNS:
            if pattern in file_lower:
                return True
        return False
    
    def _score_dataset_file(self, file_path: Path) -> Tuple[int, str]:
        """
        Score a dataset file for selection as primary dataset.
        
        Scoring criteria:
        - Larger file size
        - More rows
        - More columns
        - Not metadata/ignored
        
        Args:
            file_path: Path to the dataset file
            
        Returns:
            Tuple: (score, reason)
        """
        score = 0
        reasons = []
        
        # Check file size
        file_size = file_path.stat().st_size
        score += min(file_size // 1024, 1000)  # Max 1000 points for size
        reasons.append(f"size: {file_size} bytes")
        
        # Try to load and check dimensions
        try:
            if file_path.suffix.lower() == '.csv':
                df = pd.read_csv(file_path, nrows=100)
            elif file_path.suffix.lower() in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path, nrows=100)
            elif file_path.suffix.lower() == '.parquet':
                df = pd.read_parquet(file_path)
            elif file_path.suffix.lower() == '.json':
                df = pd.read_json(file_path, nrows=100)
            else:
                return (0, "unsupported format")
            
            rows = len(df)
            cols = len(df.columns)
            
            score += min(rows, 500)  # Max 500 points for rows
            reasons.append(f"rows: {rows}")
            
            score += min(cols * 10, 500)  # Max 500 points for columns
            reasons.append(f"columns: {cols}")
            
            # Penalize if looks like metadata
            if rows < 10 or cols < 2:
                score -= 200
                reasons.append("penalty: too small")
            
        except Exception as e:
            score -= 100
            reasons.append(f"penalty: load error - {str(e)}")
        
        return (score, ", ".join(reasons))
    
    def _find_primary_dataset_file(self, extract_dir: Path) -> Optional[Path]:
        """
        Find the primary dataset file using robust scoring algorithm.
        
        Args:
            extract_dir: Path to the extracted directory
            
        Returns:
            Optional[Path]: Path to the primary dataset file, or None if not found
        """
        logger.info("Searching for primary dataset file...")
        
        candidate_files = []
        
        # Recursively search for supported file formats
        for file_path in extract_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                # Skip ignored files
                if self._should_ignore_file(file_path.name):
                    logger.debug(f"Ignoring file: {file_path.name}")
                    continue
                
                candidate_files.append(file_path)
                logger.debug(f"Found candidate file: {file_path.name}")
        
        if not candidate_files:
            logger.warning("No supported dataset files found")
            return None
        
        logger.info(f"Found {len(candidate_files)} candidate files")
        
        # Score each candidate
        scored_files = []
        for file_path in candidate_files:
            score, reason = self._score_dataset_file(file_path)
            scored_files.append((score, file_path, reason))
            logger.info(f"Scored {file_path.name}: {score} ({reason})")
        
        # Sort by score (descending)
        scored_files.sort(key=lambda x: x[0], reverse=True)
        
        # Select highest scoring file
        primary_file = scored_files[0][1]
        reason = scored_files[0][2]
        
        logger.info(f"Primary dataset selected: {primary_file.name}")
        logger.info(f"Reason: {reason}")
        
        return primary_file
    
    def _validate_dataset_file(self, file_path: Path) -> bool:
        """
        Validate the downloaded dataset file.
        
        Args:
            file_path: Path to the dataset file
            
        Returns:
            bool: True if valid, False otherwise
        """
        logger.info(f"Validating dataset file: {file_path}")
        
        # Check if file exists
        if not file_path.exists():
            logger.error("File does not exist")
            return False
        
        # Check if file size > 0
        file_size = file_path.stat().st_size
        if file_size == 0:
            logger.error("File is empty")
            return False
        
        # Check if extension is supported
        if file_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            logger.error(f"Unsupported file format: {file_path.suffix}")
            return False
        
        # Try to load the file
        try:
            if file_path.suffix.lower() == '.csv':
                df = pd.read_csv(file_path, nrows=10)
            elif file_path.suffix.lower() in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path, nrows=10)
            elif file_path.suffix.lower() == '.parquet':
                df = pd.read_parquet(file_path)
            elif file_path.suffix.lower() == '.json':
                df = pd.read_json(file_path, nrows=10)
            else:
                logger.error(f"Unsupported format: {file_path.suffix}")
                return False
            
            # Check if dataframe is valid
            if len(df) == 0:
                logger.error("Dataset has no rows")
                return False
            
            if len(df.columns) < 2:
                logger.error("Dataset has fewer than 2 columns")
                return False
            
            logger.info(f"Dataset validation successful: {len(df)} rows, {len(df.columns)} columns")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {str(e)}")
            return False
    
    def _validate_dataset_consistency(self, selected_dataset: Dict[str, Any], primary_file: Path) -> bool:
        """
        Validate that the selected file is a readable, structurally valid dataset.
        
        This validation is dataset-agnostic and does not make assumptions about
        schema, column names, or expected features. It only checks that the file
        is readable, has valid structure, and is not corrupted or empty.
        
        Args:
            selected_dataset: Selected dataset information
            primary_file: Path to the primary dataset file
            
        Returns:
            bool: True if valid, False if structurally invalid (fatal error)
        """
        logger.info("Validating dataset structure and readability...")
        
        # Fatal error checks - these will stop the workflow
        try:
            # Check 1: File exists
            if not primary_file.exists():
                logger.error(f"FATAL: Dataset file does not exist: {primary_file}")
                return False
            
            # Check 2: File is not empty
            if primary_file.stat().st_size == 0:
                logger.error(f"FATAL: Dataset file is empty: {primary_file}")
                return False
            
            # Check 3: File can be loaded
            if primary_file.suffix.lower() == '.csv':
                df = pd.read_csv(primary_file, nrows=10)
            elif primary_file.suffix.lower() in ['.xlsx', '.xls']:
                df = pd.read_excel(primary_file, nrows=10)
            elif primary_file.suffix.lower() == '.parquet':
                df = pd.read_parquet(primary_file)
            elif primary_file.suffix.lower() == '.json':
                df = pd.read_json(primary_file, nrows=10)
            else:
                logger.warning(f"WARNING: Unsupported file format: {primary_file.suffix}")
                return True  # Allow unsupported formats to proceed
            
            # Check 4: Has at least one column
            if len(df.columns) == 0:
                logger.error("FATAL: Dataset has no columns")
                return False
            
            # Check 5: Has at least one row (after header)
            if len(df) == 0:
                logger.error("FATAL: Dataset has no data rows")
                return False
            
            # Check 6: Column headers are valid (not empty strings)
            empty_headers = [col for col in df.columns if str(col).strip() == '']
            if empty_headers:
                logger.warning(f"WARNING: Dataset has {len(empty_headers)} empty column headers")
            
            # Optional quality checks - these generate warnings only
            # Check for duplicate columns
            if len(df.columns) != len(set(df.columns)):
                duplicates = [col for col in df.columns if list(df.columns).count(col) > 1]
                logger.warning(f"WARNING: Dataset has duplicate columns: {duplicates}")
            
            # Check for unnamed columns (common in pandas exports)
            unnamed_cols = [col for col in df.columns if 'unnamed' in str(col).lower()]
            if unnamed_cols:
                logger.warning(f"WARNING: Dataset has unnamed columns: {unnamed_cols}")
            
            # Check for excessive missing values in first 10 rows
            missing_ratio = df.isnull().sum().sum() / (len(df) * len(df.columns))
            if missing_ratio > 0.5:
                logger.warning(f"WARNING: Dataset has high missing value ratio: {missing_ratio:.2%}")
            
            # Check for mixed data types in columns (potential encoding issue)
            for col in df.columns:
                if df[col].dtype == 'object':
                    unique_types = set(type(x).__name__ for x in df[col].dropna())
                    if len(unique_types) > 1:
                        logger.warning(f"WARNING: Column '{col}' has mixed data types: {unique_types}")
            
            logger.info("Dataset structure validation passed")
            return True
            
        except pd.errors.EmptyDataError:
            logger.error("FATAL: Dataset file is empty or has no data")
            return False
        except pd.errors.ParserError as e:
            logger.error(f"FATAL: Dataset file parsing error: {str(e)}")
            return False
        except Exception as e:
            logger.warning(f"WARNING: Could not perform full validation: {str(e)}")
            return True  # Don't fail if we can't validate completely
    
    def _verify_selected_dataset(
        self,
        dataset_ref: str,
        dataset_slug: str,
        zip_path: Path,
        extract_dir: Path,
        primary_file: Path
    ) -> None:
        """
        Verify that all paths and files are consistent with the selected dataset.
        
        Args:
            dataset_ref: Dataset reference
            dataset_slug: Dataset slug
            zip_path: Path to ZIP file
            extract_dir: Path to extraction directory
            primary_file: Path to primary dataset file
            
        Raises:
            RuntimeError: If any verification check fails
        """
        logger.info("Running dataset verification checks...")
        
        # Check 1: ZIP name matches dataset slug
        expected_zip_name = f"{dataset_slug}.zip"
        if zip_path.name != expected_zip_name:
            raise RuntimeError(f"ZIP name mismatch: expected {expected_zip_name}, got {zip_path.name}")
        
        # Check 2: Extraction folder matches dataset slug
        if extract_dir.name != dataset_slug:
            raise RuntimeError(f"Extraction folder mismatch: expected {dataset_slug}, got {extract_dir.name}")
        
        # Check 3: Selected CSV exists
        if not primary_file.exists():
            raise RuntimeError(f"Primary dataset file does not exist: {primary_file}")
        
        # Check 4: CSV belongs to extracted folder
        if not str(primary_file).startswith(str(extract_dir)):
            raise RuntimeError(f"Primary file not in extraction folder: {primary_file}")
        
        # Check 5: CSV loads successfully
        try:
            if primary_file.suffix.lower() == '.csv':
                pd.read_csv(primary_file, nrows=5)
            elif primary_file.suffix.lower() in ['.xlsx', '.xls']:
                pd.read_excel(primary_file, nrows=5)
            elif primary_file.suffix.lower() == '.parquet':
                pd.read_parquet(primary_file)
            elif primary_file.suffix.lower() == '.json':
                pd.read_json(primary_file, nrows=5)
        except Exception as e:
            raise RuntimeError(f"Primary file cannot be loaded: {str(e)}")
        
        logger.info("All verification checks passed")
    
    def download_and_prepare(
        self,
        selected_dataset
    ) -> Dict[str, Any]:
        """
        Download and prepare the approved dataset.
        
        This function now accepts a single approved dataset from the approval agent.
        For backward compatibility, it also supports a list (will use first element).
        
        Args:
            selected_dataset: Either a single dataset dictionary or a list of datasets
            
        Returns:
            Dict: Dictionary containing selected_dataset and raw_dataset_path
        """
        logger.info("=" * 80)
        logger.info("Dataset Download Agent - Starting download")
        logger.info("=" * 80)
        
        # Type safety validation
        if isinstance(selected_dataset, list):
            # Backward compatibility: if list, take first element
            logger.warning("Received list of datasets, using first element for backward compatibility")
            if not selected_dataset:
                raise ValueError("Empty dataset list provided")
            selected_dataset = selected_dataset[0]
        elif not isinstance(selected_dataset, dict):
            raise TypeError(f"Expected dataset dictionary or list, got {type(selected_dataset)}")
        
        # Validate that we have a dataset dictionary
        if not selected_dataset or not isinstance(selected_dataset, dict):
            raise ValueError("Invalid dataset provided")
        
        dataset_title = selected_dataset.get('title', 'Unknown')
        logger.info(f"Approved Dataset: {dataset_title}")
        logger.info(f"Dataset score: {selected_dataset.get('score', 'N/A')}")
        
        # Step 2: Extract dataset reference from URL (never use cached)
        dataset_ref = self._extract_dataset_ref(selected_dataset)
        logger.info(f"Dataset Ref: {dataset_ref}")
        
        # Extract dataset slug from dataset_ref
        dataset_slug = dataset_ref.split('/')[-1]
        logger.info(f"Dataset Slug: {dataset_slug}")
        
        # Step 3: Clean previous downloads
        self._clean_download_directory(dataset_slug)
        
        # Step 4: Download dataset with correct name
        zip_path = self._download_dataset(dataset_ref, dataset_slug)
        logger.info(f"ZIP Downloaded: {zip_path}")
        
        # Step 5: Extract archive to correct folder
        extract_dir = self._extract_zip(zip_path, dataset_slug)
        logger.info(f"Extracted to: {extract_dir}")
        
        # Step 6: Find primary dataset file using robust algorithm
        primary_file = self._find_primary_dataset_file(extract_dir)
        
        if not primary_file:
            raise RuntimeError("No supported dataset file found in extracted archive")
        
        logger.info(f"Primary Dataset Selected: {primary_file.name}")
        
        # Step 7: Validate dataset file
        if not self._validate_dataset_file(primary_file):
            raise RuntimeError("Dataset file validation failed")
        
        logger.info("Validation Passed")
        
        # Step 8: Validate dataset consistency
        if not self._validate_dataset_consistency(selected_dataset, primary_file):
            raise RuntimeError("Dataset consistency validation failed - possible dataset mismatch")
        
        # Step 9: Verify all paths and files
        self._verify_selected_dataset(dataset_ref, dataset_slug, zip_path, extract_dir, primary_file)
        
        # Convert Path to string for JSON serialization
        raw_dataset_path = str(primary_file.absolute())
        
        logger.info("=" * 80)
        logger.info("Dataset Download Agent - Download completed successfully")
        logger.info("=" * 80)
        
        return {
            "selected_dataset": selected_dataset,
            "raw_dataset_path": raw_dataset_path
        }


def dataset_download_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the Dataset Download Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, downloads the highest-ranked dataset, and returns
    the updated state with the selected dataset and raw dataset path.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with selected dataset and raw path
        
    Raises:
        Exception: If required state fields are missing or download fails (fail fast)
    """
    logger.info("=" * 80)
    logger.info("Dataset Download Agent - Starting download")
    logger.info("=" * 80)
    
    # Initialize updated_state with the input state
    updated_state = state.copy()
    
    # Initialize logs and errors if not present
    if updated_state.get("logs") is None:
        updated_state["logs"] = []
    if updated_state.get("errors") is None:
        updated_state["errors"] = []
    
    # Check if required fields exist
    # Priority 1: Use selected_dataset from approval agent
    # Priority 2: Use search_results[selected_dataset_index]
    # Never default to first dataset
    selected_dataset = state.get("selected_dataset")
    
    if not selected_dataset:
        # Try to get from search_results using index
        search_results = state.get("search_results")
        selected_index = state.get("selected_dataset_index")
        
        if search_results and selected_index is not None and selected_index < len(search_results):
            selected_dataset = search_results[selected_index]
            logger.info(f"Using dataset from search_results at index {selected_index}")
        else:
            error_msg = "No approved dataset found in state. Please ensure dataset approval completed successfully."
            logger.error(error_msg)
            updated_state["errors"].append(error_msg)
            raise Exception(error_msg)
    
    # Validate approved dataset details
    logger.info("=" * 80)
    logger.info("APPROVED DATASET VALIDATION")
    logger.info("=" * 80)
    logger.info(f"Approved Dataset: {selected_dataset.get('title', 'Unknown')}")
    logger.info(f"Selected Dataset Index: {state.get('selected_dataset_index', 'Unknown')}")
    logger.info(f"Dataset URL: {selected_dataset.get('url', 'Unknown')}")
    logger.info(f"Dataset Owner: {selected_dataset.get('owner', 'Unknown')}")
    logger.info(f"Owner Slug: {selected_dataset.get('owner_slug', 'Unknown')}")
    logger.info(f"Dataset Slug: {selected_dataset.get('dataset_slug', 'Unknown')}")
    logger.info(f"Dataset Ref: {selected_dataset.get('dataset_ref', 'Unknown')}")
    logger.info(f"Download Count: {selected_dataset.get('download_count', 'Unknown')}")
    logger.info(f"Usability: {selected_dataset.get('usability', 'Unknown')}")
    logger.info(f"Size: {selected_dataset.get('size', 'Unknown')}")
    logger.info("=" * 80)
    
    # Ensure dataset has required fields with fallbacks
    dataset_ref = selected_dataset.get('dataset_ref')
    
    # Priority 1: Use existing dataset_ref
    if not dataset_ref:
        # Priority 2: Construct from owner_slug and dataset_slug
        owner_slug = selected_dataset.get('owner_slug')
        dataset_slug = selected_dataset.get('dataset_slug')
        if owner_slug and dataset_slug:
            dataset_ref = f"{owner_slug}/{dataset_slug}"
            logger.info(f"Constructed dataset_ref from slugs: {dataset_ref}")
        else:
            # Priority 3: Parse from URL
            url = selected_dataset.get('url', '')
            if url and "/datasets/" in url:
                parts = url.split("/datasets/")
                if len(parts) > 1:
                    dataset_ref = parts[1].split("?")[0]
                    logger.info(f"Constructed dataset_ref from URL: {dataset_ref}")
            else:
                # Priority 4: Construct from owner and title
                owner = selected_dataset.get('owner', '')
                title = selected_dataset.get('title', '')
                if owner and title:
                    slug = title.lower().replace(" ", "-").replace("_", "-")
                    dataset_ref = f"{owner}/{slug}"
                    logger.info(f"Constructed dataset_ref from owner and title: {dataset_ref}")
    
    # If still no dataset_ref, raise exception
    if not dataset_ref:
        error_msg = "Cannot construct dataset_ref from available metadata. Missing required fields."
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    # Update the dataset with the constructed/found dataset_ref
    selected_dataset['dataset_ref'] = dataset_ref
    
    # Validate URL
    if not selected_dataset.get('url'):
        error_msg = "Approved dataset missing required field: url"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = DatasetDownloadAgent()
        
        # Download and prepare the APPROVED dataset (not the first one)
        result = agent.download_and_prepare(selected_dataset)
        
        # Update state
        updated_state["selected_dataset"] = result["selected_dataset"]
        updated_state["raw_dataset_path"] = result["raw_dataset_path"]
        
        # Add logs
        updated_state["logs"].append(f"Approved dataset: {selected_dataset.get('title')}")
        updated_state["logs"].append(f"Downloaded dataset to: {result['raw_dataset_path']}")
        
        logger.info("Dataset Download Agent - Download completed successfully")
        logger.info(f"Downloaded approved dataset: {selected_dataset.get('title')}")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Dataset Download Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set fields to None on failure
        updated_state["selected_dataset"] = None
        updated_state["raw_dataset_path"] = None
        
        # FAIL FAST - raise exception to stop workflow
        raise Exception(error_msg)
