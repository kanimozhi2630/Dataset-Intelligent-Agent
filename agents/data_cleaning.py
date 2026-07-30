"""
Data Profiling & Cleaning Agent

This agent is responsible for loading, profiling, and cleaning datasets.
It supports multiple file formats (CSV, Excel, Parquet, JSON), performs
automatic data profiling, applies cleaning operations, and generates a
preprocessing summary.

The agent:
- Loads datasets from raw_dataset_path
- Profiles dataset structure and quality
- Removes duplicate rows
- Trims whitespace from text columns
- Standardizes column names
- Converts numeric columns when possible
- Detects datetime columns
- Saves cleaned dataset to datasets/cleaned/
- Generates comprehensive preprocessing summary
"""

import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaningAgent:
    """
    Agent for profiling and cleaning datasets.
    
    This agent loads datasets, profiles their structure and quality,
    applies cleaning operations, and saves the cleaned version.
    """
    
    def __init__(self):
        """
        Initialize the Data Cleaning Agent.
        """
        logger.info("Initializing DataCleaningAgent")
        
        # Create cleaned datasets directory
        self.cleaned_dir = Path("datasets/cleaned")
        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("DataCleaningAgent initialized successfully")
    
    def _load_dataset(self, file_path: str) -> pd.DataFrame:
        """
        Load dataset from file based on extension.
        
        Args:
            file_path: Path to the dataset file
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            ValueError: If file format is not supported
        """
        logger.info(f"Loading dataset from: {file_path}")
        
        path = Path(file_path)
        extension = path.suffix.lower()
        
        try:
            if extension == '.csv':
                df = pd.read_csv(file_path)
            elif extension in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif extension == '.parquet':
                df = pd.read_parquet(file_path)
            elif extension == '.json':
                df = pd.read_json(file_path)
            else:
                raise ValueError(f"Unsupported file format: {extension}")
            
            logger.info(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {str(e)}")
            raise Exception(f"Dataset loading failed: {str(e)}")
    
    def _profile_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Profile the dataset structure and quality.
        
        Args:
            df: Dataset to profile
            
        Returns:
            Dict: Dataset profile information
        """
        logger.info("Profiling dataset...")
        
        profile = {
            "row_count": len(df),
            "column_count": len(df.columns),
            "column_names": list(df.columns),
            "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicate_rows": df.duplicated().sum(),
            "unique_values": {col: df[col].nunique() for col in df.columns}
        }
        
        logger.info(f"Profile: {profile['row_count']} rows, {profile['column_count']} columns")
        logger.info(f"Memory usage: {profile['memory_usage_mb']:.2f} MB")
        logger.info(f"Duplicate rows: {profile['duplicate_rows']}")
        logger.info(f"Missing values: {sum(profile['missing_values'].values())}")
        
        return profile
    
    def _standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize column names to lowercase with underscores.
        
        Args:
            df: Dataset to process
            
        Returns:
            pd.DataFrame: Dataset with standardized column names
        """
        logger.info("Standardizing column names...")
        
        df = df.copy()
        original_columns = df.columns.tolist()
        
        # Convert to lowercase, replace spaces and special chars with underscores
        df.columns = [
            col.lower()
            .replace(' ', '_')
            .replace('-', '_')
            .replace('/', '_')
            .replace('\\', '_')
            .strip()
            for col in df.columns
        ]
        
        logger.info(f"Column names standardized: {original_columns} -> {df.columns.tolist()}")
        
        return df
    
    def _trim_whitespace(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trim whitespace from string columns.
        
        Args:
            df: Dataset to process
            
        Returns:
            pd.DataFrame: Dataset with trimmed whitespace
        """
        logger.info("Trimming whitespace from text columns...")
        
        df = df.copy()
        string_columns = df.select_dtypes(include=['object']).columns
        
        for col in string_columns:
            df.loc[:, col] = df[col].astype(str).str.strip()
        
        logger.info(f"Trimmed {len(string_columns)} text columns")
        
        return df
    
    def _convert_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert columns to numeric when possible, including handling ranges and units.
        
        Args:
            df: Dataset to process
            
        Returns:
            pd.DataFrame: Dataset with converted numeric columns
        """
        logger.info("Converting columns to numeric...")
        
        df = df.copy()
        converted_count = 0
        
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if column should be numeric (80%+ numeric-like values)
                numeric_like_count = 0
                total_count = len(df[col])
                
                for val in df[col].dropna():
                    val_str = str(val).strip()
                    # Remove commas
                    val_str = val_str.replace(',', '')
                    # Check if it's a range (e.g., "1200-1300")
                    if '-' in val_str and val_str.replace('-', '').replace('.', '').isdigit():
                        numeric_like_count += 1
                    # Check if it has units (e.g., "34.46Sq. Meter", "1800 sqft")
                    elif any(char.isdigit() for char in val_str):
                        # Extract numeric part
                        import re
                        numeric_match = re.search(r'[\d.]+', val_str)
                        if numeric_match:
                            numeric_like_count += 1
                
                # If 80%+ are numeric-like, attempt conversion
                if numeric_like_count / total_count >= 0.8:
                    logger.info(f"Detected numeric-like column: {col} ({numeric_like_count}/{total_count} values)")
                    
                    converted_values = []
                    for val in df[col]:
                        if pd.isna(val):
                            converted_values.append(val)
                            continue
                        
                        val_str = str(val).strip()
                        # Remove commas
                        val_str = val_str.replace(',', '')
                        
                        # Handle ranges (e.g., "1200-1300" → 1250)
                        if '-' in val_str and val_str.replace('-', '').replace('.', '').isdigit():
                            parts = val_str.split('-')
                            try:
                                avg = (float(parts[0]) + float(parts[1])) / 2
                                converted_values.append(avg)
                                logger.debug(f"Converted range {val_str} to {avg}")
                            except ValueError:
                                converted_values.append(val)
                        # Handle units (e.g., "34.46Sq. Meter", "1800 sqft")
                        elif any(char.isdigit() for char in val_str):
                            import re
                            numeric_match = re.search(r'[\d.]+', val_str)
                            if numeric_match:
                                try:
                                    num_val = float(numeric_match.group())
                                    converted_values.append(num_val)
                                    logger.debug(f"Extracted numeric {num_val} from {val_str}")
                                except ValueError:
                                    converted_values.append(val)
                            else:
                                converted_values.append(val)
                        else:
                            converted_values.append(val)
                    
                    # Try to convert the column
                    try:
                        df.loc[:, col] = converted_values
                        df.loc[:, col] = pd.to_numeric(df[col], errors='coerce')
                        if df[col].dtype != 'object':
                            converted_count += 1
                            logger.info(f"Converted {col} to numeric using range/unit parser")
                    except Exception as e:
                        logger.debug(f"Could not convert {col}: {str(e)}")
                        df.loc[:, col] = df[col].astype(str)
        
        logger.info(f"Converted {converted_count} columns to numeric")
        
        return df
    
    def _detect_datetime_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and convert datetime columns based on column name patterns.
        
        Only attempt datetime parsing when column names indicate dates.
        
        Args:
            df: Dataset to process
            
        Returns:
            pd.DataFrame: Dataset with datetime columns converted
        """
        logger.info("Detecting datetime columns...")
        
        df = df.copy()
        datetime_columns = []
        
        # Column name patterns that indicate datetime
        datetime_patterns = [
            'date', 'time', 'timestamp', 'created', 'updated',
            'month', 'year', 'day', 'datetime', 'published',
            'posted', 'modified', 'start', 'end'
        ]
        
        for col in df.columns:
            if df[col].dtype == 'object':
                # Only check if column name suggests it's a datetime
                col_lower = col.lower()
                if any(pattern in col_lower for pattern in datetime_patterns):
                    # Sample a few values to check if they look like dates
                    sample = df[col].dropna().head(5)
                    if len(sample) > 0:
                        try:
                            # Try parsing as datetime
                            pd.to_datetime(sample, errors='raise')
                            datetime_columns.append(col)
                            logger.debug(f"Detected datetime column: {col}")
                        except Exception:
                            pass
        
        # Convert detected datetime columns
        for col in datetime_columns:
            try:
                df.loc[:, col] = pd.to_datetime(df[col], errors='coerce')
                logger.info(f"Converted {col} to datetime")
            except Exception:
                pass
        
        logger.info(f"Detected and converted {len(datetime_columns)} datetime columns")
        
        return df
    
    def _clean_dataset(self, df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Clean the dataset by applying various cleaning operations.
        
        Args:
            df: Dataset to clean
            
        Returns:
            tuple: (cleaned dataset, cleaning statistics)
        """
        logger.info("Starting data cleaning...")
        
        rows_before = len(df)
        
        # Remove duplicate rows
        duplicates_before = df.duplicated().sum()
        df = df.drop_duplicates()
        duplicates_removed = duplicates_before - df.duplicated().sum()
        
        # Standardize column names
        df = self._standardize_column_names(df)
        
        # Trim whitespace
        df = self._trim_whitespace(df)
        
        # Convert numeric columns
        df = self._convert_numeric_columns(df)
        
        # Detect datetime columns
        df = self._detect_datetime_columns(df)
        
        rows_after = len(df)
        
        cleaning_stats = {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "duplicates_removed": duplicates_removed,
            "missing_values_per_column": df.isnull().sum().to_dict(),
            "numeric_columns": list(df.select_dtypes(include=['number']).columns),
            "categorical_columns": list(df.select_dtypes(include=['object']).columns),
            "datetime_columns": list(df.select_dtypes(include=['datetime64']).columns),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024)
        }
        
        logger.info(f"Cleaning complete: {rows_before} -> {rows_after} rows")
        logger.info(f"Duplicates removed: {duplicates_removed}")
        
        return df, cleaning_stats
    
    def _save_cleaned_dataset(self, df: pd.DataFrame, original_path: str) -> str:
        """
        Save cleaned dataset to datasets/cleaned/ directory.
        
        Args:
            df: Cleaned dataset to save
            original_path: Original dataset path for naming
            
        Returns:
            str: Path to saved cleaned dataset
        """
        logger.info("Saving cleaned dataset...")
        
        # Generate output filename
        original_name = Path(original_path).stem
        cleaned_path = self.cleaned_dir / f"{original_name}_cleaned.csv"
        
        # Save as CSV
        df.to_csv(cleaned_path, index=False)
        
        logger.info(f"Cleaned dataset saved to: {cleaned_path}")
        
        return str(cleaned_path.absolute())
    
    def profile_and_clean(self, raw_dataset_path: str) -> Dict[str, Any]:
        """
        Load, profile, and clean the dataset.
        
        Args:
            raw_dataset_path: Path to the raw dataset
            
        Returns:
            Dict: Dictionary containing cleaned_dataset_path and preprocessing_summary
        """
        logger.info("=" * 80)
        logger.info("Data Cleaning Agent - Starting profiling and cleaning")
        logger.info("=" * 80)
        
        # Load dataset
        df = self._load_dataset(raw_dataset_path)
        
        # Profile dataset
        profile = self._profile_dataset(df)
        
        # Clean dataset
        cleaned_df, cleaning_stats = self._clean_dataset(df)
        
        # Save cleaned dataset
        cleaned_path = self._save_cleaned_dataset(cleaned_df, raw_dataset_path)
        
        # Generate preprocessing summary
        preprocessing_summary = {
            "rows_before": cleaning_stats["rows_before"],
            "rows_after": cleaning_stats["rows_after"],
            "duplicates_removed": cleaning_stats["duplicates_removed"],
            "missing_values_per_column": cleaning_stats["missing_values_per_column"],
            "numeric_columns": cleaning_stats["numeric_columns"],
            "categorical_columns": cleaning_stats["categorical_columns"],
            "datetime_columns": cleaning_stats["datetime_columns"],
            "memory_usage_mb": cleaning_stats["memory_usage_mb"],
            "original_profile": profile
        }
        
        logger.info("=" * 80)
        logger.info("Data Cleaning Agent - Profiling and cleaning completed successfully")
        logger.info("=" * 80)
        
        return {
            "cleaned_dataset_path": cleaned_path,
            "preprocessing_summary": preprocessing_summary
        }


def data_cleaning_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the Data Cleaning Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, loads and cleans the dataset, and returns the
    updated state with the cleaned dataset path and preprocessing summary.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with cleaned dataset path and summary
        
    Raises:
        Exception: If required state fields are missing or cleaning fails
    """
    logger.info("=" * 80)
    logger.info("Data Cleaning Agent - Starting profiling and cleaning")
    logger.info("=" * 80)
    
    # Initialize updated_state with the input state
    updated_state = state.copy()
    
    # Initialize logs and errors if not present
    if updated_state.get("logs") is None:
        updated_state["logs"] = []
    if updated_state.get("errors") is None:
        updated_state["errors"] = []
    
    # Check if required fields exist
    if not state.get("raw_dataset_path"):
        error_msg = "Raw dataset path not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = DataCleaningAgent()
        
        # Profile and clean dataset
        result = agent.profile_and_clean(state["raw_dataset_path"])
        
        # Update state
        updated_state["cleaned_dataset_path"] = result["cleaned_dataset_path"]
        updated_state["preprocessing_summary"] = result["preprocessing_summary"]
        
        # Add logs
        updated_state["logs"].append(f"Cleaned dataset saved to: {result['cleaned_dataset_path']}")
        updated_state["logs"].append(f"Rows: {result['preprocessing_summary']['rows_before']} -> {result['preprocessing_summary']['rows_after']}")
        updated_state["logs"].append(f"Duplicates removed: {result['preprocessing_summary']['duplicates_removed']}")
        
        logger.info("Data Cleaning Agent - Profiling and cleaning completed successfully")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Data Cleaning Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set fields to None on failure
        updated_state["cleaned_dataset_path"] = None
        updated_state["preprocessing_summary"] = None
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite cleaning failure")
        logger.info("=" * 80)
        
        return updated_state
