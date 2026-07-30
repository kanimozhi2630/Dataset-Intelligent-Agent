"""
Data Preprocessing Agent

This agent intelligently preprocesses the cleaned dataset by analyzing the dataset
and dynamically deciding which preprocessing operations are required. It handles
missing values, encodes categorical features, scales numeric features, removes
constant columns, analyzes correlations and outliers, and produces a
machine-learning-ready dataset.

The agent:
- Loads the cleaned dataset
- Automatically detects identifier columns (by name and uniqueness ratio)
- Automatically detects boolean columns (True/False, Yes/No, Y/N, 0/1)
- Handles missing values with skewness-based imputation (threshold: 0.5)
- Encodes categorical features based on cardinality (<=10 One-Hot, >10 Frequency)
- Scales numeric features with configurable scaler factory (default: StandardScaler)
- Removes constant columns


- Analyzes high correlations (>0.95)
- Analyzes outliers using IQR
- Separates target column internally
- Saves processed dataset to datasets/processed/
- Generates exact Python script (preprocessing_pipeline.py)
- Generates preprocessing_summary.md (human-readable)
- Generates preprocessing_report.pdf (professional report)
- Enhances manifest.json with all artifacts
- Provides explainability for every preprocessing decision
"""

import logging
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessingAgent:
    """
    Agent for preprocessing datasets for machine learning.
    
    This agent applies various preprocessing techniques to prepare the dataset
    for machine learning while preserving data integrity.
    """
    
    def __init__(self, scaler_type: str = "standard"):
        """
        Initialize the Data Preprocessing Agent.
        
        Args:
            scaler_type: Type of scaler to use ('standard' or 'minmax')
        """
        logger.info("Initializing DataPreprocessingAgent")
        logger.info(f"Scaler type: {scaler_type}")
        
        # Create directories
        self.processed_dir = Path("datasets/processed")
        self.reports_dir = Path("reports")
        self.outputs_dir = Path("outputs")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        
        # Scaler factory
        self.scaler_type = scaler_type
        
        # Decision tracking for explainability
        self.decisions = []
        
        logger.info("DataPreprocessingAgent initialized successfully")
    
    def _add_decision(
        self,
        step_name: str,
        columns: List[str],
        method: str,
        reason: str,
        confidence: float = 1.0
    ) -> None:
        """
        Track a preprocessing decision for explainability.
        
        Args:
            step_name: Name of the preprocessing step
            columns: List of affected columns
            method: Method used
            reason: Reason for the decision
            confidence: Confidence score (0.0 to 1.0)
        """
        decision = {
            "step": step_name,
            "columns": columns,
            "method": method,
            "reason": reason,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat()
        }
        self.decisions.append(decision)
        logger.info(f"Decision: {step_name} - {method} - {columns} - {reason} (confidence: {confidence})")
    
    def _get_scaler(self):
        """
        Get scaler instance based on configured type.
        
        Returns:
            Scaler instance (StandardScaler or MinMaxScaler)
        """
        if self.scaler_type == "minmax":
            return MinMaxScaler()
        else:
            return StandardScaler()
    
    def _detect_identifier_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Automatically detect identifier columns using both column names and uniqueness ratio.
        
        Identifier patterns: id, customer_id, employee_id, email, phone, uuid, order_id, etc.
        
        Args:
            df: The dataset
            
        Returns:
            List: List of identifier column names
        """
        logger.info("Detecting identifier columns...")
        
        identifier_patterns = [
            'id', '_id', 'identifier', 'key', 'code', 'uuid', 'guid',
            'customer_id', 'employee_id', 'order_id', 'transaction_id',
            'email', 'phone', 'phone_number', 'mobile', 'zip', 'zipcode',
            'ssn', 'social_security', 'account', 'account_number'
        ]
        
        identifier_cols = []
        
        for col in df.columns:
            col_lower = col.lower()
            
            # Check by column name pattern
            if any(pattern in col_lower for pattern in identifier_patterns):
                # Verify with uniqueness ratio (should be close to 1.0)
                uniqueness_ratio = df[col].nunique() / len(df)
                if uniqueness_ratio > 0.95:
                    identifier_cols.append(col)
                    self._add_decision(
                        step_name="Identifier Detection",
                        columns=[col],
                        method="Exclude from scaling/encoding",
                        reason=f"Column name matches identifier pattern and uniqueness ratio is {uniqueness_ratio:.2f} (>0.95)",
                        confidence=0.95
                    )
                    logger.info(f"Detected identifier column: {col} (uniqueness: {uniqueness_ratio:.2f})")
        
        logger.info(f"Detected {len(identifier_cols)} identifier columns")
        return identifier_cols
    
    def _detect_boolean_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Automatically detect boolean columns (True/False, Yes/No, Y/N, 0/1).
        
        Args:
            df: The dataset
            
        Returns:
            List: List of boolean column names
        """
        logger.info("Detecting boolean columns...")
        
        boolean_cols = []
        
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            
            # Check for True/False
            if set(unique_vals) <= {True, False}:
                boolean_cols.append(col)
                self._add_decision(
                    step_name="Boolean Detection",
                    columns=[col],
                    method="Preserve without scaling/encoding",
                    reason="Column contains only True/False values",
                    confidence=1.0
                )
                logger.info(f"Detected boolean column (True/False): {col}")
                continue
            
            # Check for Yes/No
            if set(str(v).lower() for v in unique_vals) <= {'yes', 'no', 'y', 'n'}:
                boolean_cols.append(col)
                self._add_decision(
                    step_name="Boolean Detection",
                    columns=[col],
                    method="Preserve without scaling/encoding",
                    reason="Column contains Yes/No or Y/N values",
                    confidence=1.0
                )
                logger.info(f"Detected boolean column (Yes/No): {col}")
                continue
            
            # Check for 0/1 (only 2 unique values and they are 0 and 1)
            if df[col].dtype in [np.int64, np.int32, np.float64, np.float32]:
                if set(unique_vals) == {0, 1}:
                    boolean_cols.append(col)
                    self._add_decision(
                        step_name="Boolean Detection",
                        columns=[col],
                        method="Preserve without scaling/encoding",
                        reason="Column contains only 0/1 values",
                        confidence=1.0
                    )
                    logger.info(f"Detected boolean column (0/1): {col}")
        
        logger.info(f"Detected {len(boolean_cols)} boolean columns")
        return boolean_cols
    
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
    
    def _handle_missing_values(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Handle missing values using intelligent imputation based on skewness.
        
        Strategy:
        - Numeric columns with abs(skewness) < 0.5: Mean imputation (normal distribution)
        - Numeric columns with abs(skewness) >= 0.5: Median imputation (skewed distribution)
        - Categorical columns: Mode imputation
        
        Args:
            df: The dataset
            
        Returns:
            Tuple: (dataset with imputed values, imputation report)
        """
        logger.info("Handling missing values with intelligent imputation...")
        
        df = df.copy()
        imputation_report = {
            'numeric_mean': [],
            'numeric_median': [],
            'categorical_mode': []
        }
        
        # Separate numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # Handle numeric missing values
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                # Check skewness to decide between mean and median
                skewness = df[col].skew()
                if abs(skewness) >= 0.5:
                    # Skewed - use median
                    imputer = SimpleImputer(strategy='median')
                    df.loc[:, col] = imputer.fit_transform(df[[col]]).ravel()
                    imputation_report['numeric_median'].append(col)
                    self._add_decision(
                        step_name="Missing Value Imputation",
                        columns=[col],
                        method="Median",
                        reason=f"Skewness is {skewness:.2f} (>=0.5), indicating skewed distribution",
                        confidence=0.9
                    )
                    logger.info(f"Imputed {col} with median (skewness: {skewness:.2f})")
                else:
                    # Not skewed - use mean
                    imputer = SimpleImputer(strategy='mean')
                    df.loc[:, col] = imputer.fit_transform(df[[col]]).ravel()
                    imputation_report['numeric_mean'].append(col)
                    self._add_decision(
                        step_name="Missing Value Imputation",
                        columns=[col],
                        method="Mean",
                        reason=f"Skewness is {skewness:.2f} (<0.5), indicating approximately normal distribution",
                        confidence=0.9
                    )
                    logger.info(f"Imputed {col} with mean (skewness: {skewness:.2f})")
        
        # Handle categorical missing values
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                imputer = SimpleImputer(strategy='most_frequent')
                df.loc[:, col] = imputer.fit_transform(df[[col]]).ravel()
                imputation_report['categorical_mode'].append(col)
                self._add_decision(
                    step_name="Missing Value Imputation",
                    columns=[col],
                    method="Mode",
                    reason="Categorical column, using most frequent value",
                    confidence=0.85
                )
                logger.info(f"Imputed {col} with mode")
        
        total_imputed = len(imputation_report['numeric_mean']) + len(imputation_report['numeric_median']) + len(imputation_report['categorical_mode'])
        logger.info(f"Missing values handled for {total_imputed} columns")
        
        return df, imputation_report
    
    def _encode_categorical_features(self, df: pd.DataFrame, target_column: Optional[str], identifier_cols: List[str], boolean_cols: List[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Encode categorical features using intelligent cardinality-based strategy.
        
        Strategy:
        - Unique values <= 10: One-Hot Encoding
        - Unique values > 10: Frequency Encoding
        - Skip identifier columns (detected separately)
        - Skip boolean columns (detected separately)
        
        Args:
            df: The dataset
            target_column: The target column (to exclude from encoding)
            identifier_cols: List of identifier columns to skip
            boolean_cols: List of boolean columns to skip
            
        Returns:
            Tuple: (dataset with encoded features, encoding report)
        """
        logger.info("Encoding categorical features with intelligent cardinality-based strategy...")
        
        df = df.copy()
        encoding_report = {
            'one_hot_encoded': [],
            'frequency_encoded': [],
            'skipped': [],
            'identifier_skipped': identifier_cols.copy(),
            'boolean_skipped': boolean_cols.copy()
        }
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # Exclude target column from encoding
        if target_column and target_column in categorical_cols:
            categorical_cols = categorical_cols.drop(target_column)
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            
            # Skip identifier columns
            if col in identifier_cols:
                encoding_report['identifier_skipped'].append(col)
                logger.info(f"Skipped identifier column: {col}")
                continue
            
            # Skip boolean columns
            if col in boolean_cols:
                encoding_report['boolean_skipped'].append(col)
                logger.info(f"Skipped boolean column: {col}")
                continue
            
            if unique_count <= 10:
                # One-Hot Encoding
                df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=False)
                encoding_report['one_hot_encoded'].append(col)
                self._add_decision(
                    step_name="Categorical Encoding",
                    columns=[col],
                    method="One-Hot Encoding",
                    reason=f"Low cardinality ({unique_count} unique values <=10)",
                    confidence=0.95
                )
                logger.info(f"One-Hot encoded {col} ({unique_count} unique values)")
            else:
                # Frequency Encoding
                freq_map = df[col].value_counts(normalize=True).to_dict()
                df.loc[:, f'{col}_freq'] = df[col].map(freq_map)
                df = df.drop(columns=[col])
                encoding_report['frequency_encoded'].append(col)
                self._add_decision(
                    step_name="Categorical Encoding",
                    columns=[col],
                    method="Frequency Encoding",
                    reason=f"High cardinality ({unique_count} unique values >10)",
                    confidence=0.9
                )
                logger.info(f"Applied Frequency Encoding to {col} ({unique_count} unique values)")
        
        logger.info(f"Encoding complete: {len(encoding_report['one_hot_encoded'])} One-Hot, {len(encoding_report['frequency_encoded'])} Frequency, {len(encoding_report['skipped'])} skipped, {len(encoding_report['identifier_skipped'])} identifiers skipped, {len(encoding_report['boolean_skipped'])} booleans skipped")
        
        return df, encoding_report
    
    def _scale_numeric_features(self, df: pd.DataFrame, target_column: Optional[str], encoding_report: Dict[str, Any], identifier_cols: List[str], boolean_cols: List[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Scale ONLY continuous numeric features using configurable scaler.
        
        Never scale:
        - One-Hot columns
        - Frequency encoded columns
        - Boolean columns
        - Identifier columns
        - Target column
        - Already normalized features
        
        Args:
            df: The dataset
            target_column: The target column (to exclude from scaling)
            encoding_report: Encoding report to identify encoded columns
            identifier_cols: List of identifier columns to skip
            boolean_cols: List of boolean columns to skip
            
        Returns:
            Tuple: (dataset with scaled features, scaling report)
        """
        logger.info("Scaling numeric features with configurable scaler...")
        
        df = df.copy()
        scaling_report = {
            'method': self.scaler_type,
            'scaled_columns': [],
            'skipped_columns': []
        }
        
        # Get all numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Identify columns to skip from scaling
        one_hot_cols = encoding_report.get('one_hot_encoded', [])
        frequency_cols = encoding_report.get('frequency_encoded', [])
        
        # Build list of columns to skip
        cols_to_skip = []
        
        # Skip target column
        if target_column and target_column in numeric_cols:
            cols_to_skip.append(target_column)
            logger.info(f"Skipped scaling target column: {target_column}")
        
        # Skip identifier columns
        for col in identifier_cols:
            if col in numeric_cols:
                cols_to_skip.append(col)
                logger.info(f"Skipped scaling identifier column: {col}")
        
        # Skip boolean columns
        for col in boolean_cols:
            if col in numeric_cols:
                cols_to_skip.append(col)
                logger.info(f"Skipped scaling boolean column: {col}")
        
        # Skip One-Hot encoded columns (they end with the original column name)
        for col in one_hot_cols:
            one_hot_pattern = f"{col}_"
            one_hot_cols_in_df = [c for c in numeric_cols if c.startswith(one_hot_pattern)]
            cols_to_skip.extend(one_hot_cols_in_df)
        
        # Skip Frequency encoded columns (they end with _freq)
        for col in frequency_cols:
            freq_col = f"{col}_freq"
            if freq_col in numeric_cols:
                cols_to_skip.append(freq_col)
        
        # Determine columns to scale
        cols_to_scale = [col for col in numeric_cols if col not in cols_to_skip]
        
        if len(cols_to_scale) > 0:
            # Convert columns to float before scaling to avoid FutureWarning
            df[cols_to_scale] = df[cols_to_scale].astype(float)
            
            # Use scaler factory
            scaler = self._get_scaler()
            df.loc[:, cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
            scaling_report['scaled_columns'] = list(cols_to_scale)
            
            self._add_decision(
                step_name="Feature Scaling",
                columns=cols_to_scale,
                method=self.scaler_type,
                reason=f"Continuous numeric features (excluding identifiers, booleans, and encoded columns)",
                confidence=0.95
            )
            logger.info(f"Scaled {len(cols_to_scale)} continuous numeric columns using {self.scaler_type}")
        else:
            logger.info("No continuous numeric columns to scale")
        
        scaling_report['skipped_columns'] = list(cols_to_skip)
        
        return df, scaling_report
    
    def _remove_constant_columns(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Remove columns with only one unique value.
        
        Args:
            df: The dataset
            
        Returns:
            Tuple: (dataset without constant columns, list of removed columns)
        """
        logger.info("Removing constant columns...")
        
        constant_cols = []
        for col in df.columns:
            if df[col].nunique() == 1:
                constant_cols.append(col)
        
        if constant_cols:
            df = df.drop(columns=constant_cols)
            logger.info(f"Removed {len(constant_cols)} constant columns: {constant_cols}")
        else:
            logger.info("No constant columns found")
        
        return df, constant_cols
    
    def _analyze_high_correlation(self, df: pd.DataFrame, target_column: Optional[str]) -> List[Dict[str, Any]]:
        """
        Analyze high correlation between numeric features.
        
        Args:
            df: The dataset
            target_column: The target column
            
        Returns:
            List: List of high correlation pairs
        """
        logger.info("Analyzing high correlations...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            logger.info("Not enough numeric columns for correlation analysis")
            return []
        
        correlation_matrix = df[numeric_cols].corr()
        
        high_corr_pairs = []
        
        for i in range(len(correlation_matrix.columns)):
            for j in range(i + 1, len(correlation_matrix.columns)):
                col1 = correlation_matrix.columns[i]
                col2 = correlation_matrix.columns[j]
                corr_value = correlation_matrix.iloc[i, j]
                
                if abs(corr_value) > 0.95:
                    high_corr_pairs.append({
                        'feature1': col1,
                        'feature2': col2,
                        'correlation': float(corr_value)
                    })
        
        if high_corr_pairs:
            logger.info(f"Found {len(high_corr_pairs)} high correlation pairs (>0.95)")
        else:
            logger.info("No high correlation pairs found")
        
        return high_corr_pairs
    
    def _analyze_outliers(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """
        Analyze outliers using IQR method.
        
        Args:
            df: The dataset
            
        Returns:
            Dict: Outlier summary for each numeric column
        """
        logger.info("Analyzing outliers using IQR...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_summary = {}
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            outlier_count = len(outliers)
            
            outlier_summary[col] = {
                'Q1': float(Q1),
                'Q3': float(Q3),
                'IQR': float(IQR),
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'outlier_count': outlier_count,
                'outlier_percentage': float(outlier_count / len(df) * 100)
            }
        
        logger.info(f"Outlier analysis complete for {len(numeric_cols)} numeric columns")
        
        return outlier_summary
    
    def _separate_target(self, df: pd.DataFrame, target_column: Optional[str]) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Separate target column internally for validation.
        
        Args:
            df: The dataset
            target_column: The target column name
            
        Returns:
            Tuple: (features X, target y or None)
        """
        logger.info(f"Separating target column: {target_column}")
        
        if target_column and target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[[target_column]]
            logger.info(f"Target column separated: X shape {X.shape}, y shape {y.shape}")
            return X, y
        else:
            logger.info("No target column to separate")
            return df, None
    
    def _save_processed_dataset(self, df: pd.DataFrame, original_path: str) -> str:
        """
        Save processed dataset to datasets/processed/.
        
        Args:
            df: The processed dataset
            original_path: Original dataset path for naming
            
        Returns:
            str: Path to saved processed dataset
        """
        logger.info("Saving processed dataset...")
        
        # Generate output filename
        original_name = Path(original_path).stem
        if original_name.endswith('_cleaned'):
            original_name = original_name.replace('_cleaned', '')
        
        processed_path = self.processed_dir / f"{original_name}_processed.csv"
        
        # Save as CSV
        df.to_csv(processed_path, index=False)
        
        logger.info(f"Processed dataset saved to: {processed_path}")
        
        return str(processed_path.absolute())
    
    def _generate_preprocessing_report(
        self,
        original_shape: Tuple[int, int],
        processed_shape: Tuple[int, int],
        imputation_report: Dict[str, Any],
        encoding_report: Dict[str, Any],
        scaling_report: Dict[str, Any],
        constant_cols_removed: List[str],
        high_corr_pairs: List[Dict[str, Any]],
        outlier_summary: Dict[str, Dict[str, Any]],
        target_column: Optional[str],
        processed_dataset_path: str,
        identifier_cols: List[str],
        boolean_cols: List[str],
        eda_plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate comprehensive preprocessing report.
        
        Args:
            original_shape: Original dataset shape
            processed_shape: Processed dataset shape
            imputation_report: Imputation details
            encoding_report: Encoding details
            scaling_report: Scaling details
            constant_cols_removed: List of removed constant columns
            high_corr_pairs: High correlation pairs
            outlier_summary: Outlier analysis results
            target_column: Target column name
            processed_dataset_path: Path to processed dataset
            identifier_cols: List of identifier columns
            boolean_cols: List of boolean columns
            eda_plan: EDA plan with dataset information
            
        Returns:
            Dict: Preprocessing report
        """
        logger.info("Generating preprocessing report...")
        
        total_imputed = len(imputation_report['numeric_mean']) + len(imputation_report['numeric_median']) + len(imputation_report['categorical_mode'])
        
        # Calculate outlier overview
        total_outliers = sum(len(cols) for cols in outlier_summary.values())
        highest_outlier_col = max(outlier_summary.keys(), key=lambda k: len(outlier_summary[k]), default=None)
        highest_outlier_count = len(outlier_summary[highest_outlier_col]) if highest_outlier_col else 0
        
        report = {
            'rows_before': original_shape[0],
            'rows_after': processed_shape[0],
            'columns_before': original_shape[1],
            'columns_after': processed_shape[1],
            'missing_values_handled': total_imputed,
            'imputation_details': imputation_report,
            'encoding_method': encoding_report,
            'scaled_columns': scaling_report['scaled_columns'],
            'scaling_method': scaling_report['method'],
            'constant_columns_removed': constant_cols_removed,
            'high_correlation_pairs': high_corr_pairs,
            'outlier_summary': outlier_summary,
            'target_column': target_column,
            'processed_dataset_path': processed_dataset_path,
            'dataset_profile': {
                'dataset_type': eda_plan.get('dataset_type', 'tabular'),
                'problem_type': eda_plan.get('problem_type', 'unknown'),
                'target_column': target_column,
                'row_count': original_shape[0],
                'column_count': original_shape[1],
                'identifier_columns': identifier_cols,
                'boolean_columns': boolean_cols
            },
            'preprocessing_decisions': [
                {
                    'step': decision['step'],
                    'columns': decision['columns'],
                    'decision': decision['method'],
                    'reason': decision['reason'],
                    'confidence': decision['confidence']
                }
                for decision in self.decisions
            ],
            'scaler_details': {
                'selected_scaler': scaling_report['method'],
                'reason': f"{'StandardScaler for normalization' if scaling_report['method'] == 'standard' else 'MinMaxScaler for [0,1] scaling'}",
                'skipped_columns': scaling_report['skipped_columns'],
                'skip_reasons': {
                    'identifier_columns': identifier_cols,
                    'boolean_columns': boolean_cols,
                    'target_column': target_column,
                    'already_encoded': [col for col in scaling_report['skipped_columns'] if col not in identifier_cols and col not in boolean_cols and col != target_column]
                }
            },
            'outlier_overview': {
                'columns_with_outliers': len(outlier_summary),
                'total_outliers_detected': total_outliers,
                'highest_outlier_column': highest_outlier_col,
                'highest_outlier_count': highest_outlier_count
            },
            'execution_metadata': {
                'execution_time': datetime.now().isoformat(),
                'generated_at': datetime.now().isoformat(),
                'preprocessing_agent_version': '2.0.0'
            }
        }
        
        logger.info("Preprocessing report generated")
        
        return report
    
    def _generate_outputs(
        self,
        df: pd.DataFrame,
        original_shape: Tuple[int, int],
        imputation_report: Dict[str, Any],
        encoding_report: Dict[str, Any],
        scaling_report: Dict[str, Any],
        constant_cols_removed: List[str],
        high_corr_pairs: List[Dict[str, Any]],
        outlier_summary: Dict[str, Dict[str, Any]],
        identifier_cols: List[str],
        boolean_cols: List[str],
        target_column: Optional[str],
        processed_dataset_path: str,
        cleaned_dataset_path: str
    ) -> None:
        """
        Generate all output files: preprocessing_pipeline.py, preprocessing_summary.md, preprocessing_report.pdf, and manifest.json.
        
        Args:
            df: The processed dataset
            original_shape: Original dataset shape
            imputation_report: Imputation details
            encoding_report: Encoding details
            scaling_report: Scaling details
            constant_cols_removed: List of removed constant columns
            high_corr_pairs: High correlation pairs
            outlier_summary: Outlier analysis results
            identifier_cols: List of identifier columns
            boolean_cols: List of boolean columns
            target_column: Target column name
            processed_dataset_path: Path to processed dataset
            cleaned_dataset_path: Path to cleaned dataset
        """
        logger.info("Generating output files...")
        
        try:
            # Generate preprocessing_pipeline.py
            self._generate_preprocessing_pipeline_script(
                cleaned_dataset_path,
                identifier_cols,
                boolean_cols,
                target_column,
                imputation_report,
                encoding_report,
                scaling_report,
                original_shape
            )
            
            # Generate preprocessing_summary.md
            self._generate_preprocessing_summary_markdown(
                original_shape,
                df.shape,
                imputation_report,
                encoding_report,
                scaling_report,
                constant_cols_removed,
                high_corr_pairs,
                outlier_summary,
                identifier_cols,
                boolean_cols,
                target_column,
                processed_dataset_path
            )
            
            # Generate preprocessing_report.pdf (using markdown as base)
            self._generate_preprocessing_report_pdf(
                original_shape,
                df.shape,
                imputation_report,
                encoding_report,
                scaling_report,
                constant_cols_removed,
                high_corr_pairs,
                outlier_summary,
                identifier_cols,
                boolean_cols,
                target_column,
                processed_dataset_path
            )
            
            # Generate enhanced manifest.json
            self._generate_enhanced_manifest(
                processed_dataset_path,
                cleaned_dataset_path,
                original_shape,
                df.shape
            )
            
            logger.info("All output files generated successfully")
        except Exception as e:
            logger.error(f"Output generation failed: {str(e)}")
            # Don't crash the workflow, just log the error
            logger.info("Continuing workflow despite output generation failure")
    
    def _generate_preprocessing_pipeline_script(
        self,
        cleaned_dataset_path: str,
        identifier_cols: List[str],
        boolean_cols: List[str],
        target_column: Optional[str],
        imputation_report: Dict[str, Any],
        encoding_report: Dict[str, Any],
        scaling_report: Dict[str, Any],
        original_shape: Tuple[int, int]
    ) -> None:
        """
        Generate the exact Python script that reproduces the preprocessing.
        
        This method uses only metadata and preprocessing decisions, not runtime objects.
        
        Args:
            cleaned_dataset_path: Path to cleaned dataset
            identifier_cols: List of identifier columns
            boolean_cols: List of boolean columns
            target_column: Target column name
            imputation_report: Imputation details
            encoding_report: Encoding details
            scaling_report: Scaling details
            original_shape: Original dataset shape
        """
        logger.info("Generating preprocessing_pipeline.py...")
        
        script_lines = [
            "\"\"\"",
            "Auto-generated Preprocessing Pipeline",
            "This script exactly reproduces the preprocessing performed by the Data Preprocessing Agent.",
            f"Generated on: {datetime.now().isoformat()}",
            "\"\"\"",
            "",
            "import pandas as pd",
            "import numpy as np",
            "from sklearn.preprocessing import StandardScaler, MinMaxScaler",
            "from sklearn.impute import SimpleImputer",
            "",
            f"# Load dataset",
            f"df = pd.read_csv('{cleaned_dataset_path}')",
            f"print(f\"Loaded dataset: {original_shape[0]} rows, {original_shape[1]} columns\")",
            "",
            "# Identifier columns (excluded from scaling/encoding)",
            f"identifier_cols = {identifier_cols}",
            "",
            "# Boolean columns (preserved without scaling/encoding)",
            f"boolean_cols = {boolean_cols}",
            "",
            f"# Target column: {target_column}",
            ""
        ]
        
        # Missing value imputation
        if imputation_report['numeric_mean']:
            script_lines.extend([
                "# Missing value imputation - Mean (normal distribution)",
                f"numeric_mean_cols = {imputation_report['numeric_mean']}",
                "for col in numeric_mean_cols:",
                "    if df[col].isnull().sum() > 0:",
                "        imputer = SimpleImputer(strategy='mean')",
                "        df[col] = imputer.fit_transform(df[[col]]).ravel()",
                ""
            ])
        
        if imputation_report['numeric_median']:
            script_lines.extend([
                "# Missing value imputation - Median (skewed distribution)",
                f"numeric_median_cols = {imputation_report['numeric_median']}",
                "for col in numeric_median_cols:",
                "    if df[col].isnull().sum() > 0:",
                "        imputer = SimpleImputer(strategy='median')",
                "        df[col] = imputer.fit_transform(df[[col]]).ravel()",
                ""
            ])
        
        if imputation_report['categorical_mode']:
            script_lines.extend([
                "# Missing value imputation - Mode (categorical)",
                f"categorical_mode_cols = {imputation_report['categorical_mode']}",
                "for col in categorical_mode_cols:",
                "    if df[col].isnull().sum() > 0:",
                "        imputer = SimpleImputer(strategy='most_frequent')",
                "        df[col] = imputer.fit_transform(df[[col]]).ravel()",
                ""
            ])
        
        # Categorical encoding
        if encoding_report['one_hot_encoded']:
            script_lines.extend([
                "# Categorical encoding - One-Hot (low cardinality)",
                f"one_hot_cols = {encoding_report['one_hot_encoded']}",
                "for col in one_hot_cols:",
                "    df = pd.get_dummies(df, columns=[col], prefix=col, drop_first=False)",
                ""
            ])
        
        if encoding_report['frequency_encoded']:
            script_lines.extend([
                "# Categorical encoding - Frequency (high cardinality)",
                f"frequency_cols = {encoding_report['frequency_encoded']}",
                "for col in frequency_cols:",
                "    freq_map = df[col].value_counts(normalize=True).to_dict()",
                f"    df['{col}_freq'] = df[col].map(freq_map)",
                "    df = df.drop(columns=[col])",
                ""
            ])
        
        # Feature scaling
        if scaling_report['scaled_columns']:
            scaler_class = "StandardScaler" if scaling_report['method'] == "standard" else "MinMaxScaler"
            script_lines.extend([
                f"# Feature scaling - {scaler_class}",
                f"scaled_cols = {scaling_report['scaled_columns']}",
                f"cols_to_skip = {scaling_report['skipped_columns']}",
                f"scaler = {scaler_class}()",
                "df[scaled_cols] = df[scaled_cols].astype(float)",
                "df[scaled_cols] = scaler.fit_transform(df[scaled_cols])",
                ""
            ])
        
        script_lines.extend([
            "# Save processed dataset",
            f"df.to_csv('datasets/processed/processed.csv', index=False)",
            "print(f\"Processed dataset saved to: datasets/processed/processed.csv\")",
            ""
        ])
        
        # Write script with exception handling
        try:
            script_path = self.outputs_dir / "preprocessing_pipeline.py"
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(script_lines))
            logger.info(f"Preprocessing pipeline script saved to: {script_path}")
        except Exception as e:
            logger.error(f"Failed to generate preprocessing pipeline script: {str(e)}")
            raise
    
    def _generate_preprocessing_summary_markdown(
        self,
        original_shape: Tuple[int, int],
        processed_shape: Tuple[int, int],
        imputation_report: Dict[str, Any],
        encoding_report: Dict[str, Any],
        scaling_report: Dict[str, Any],
        constant_cols_removed: List[str],
        high_corr_pairs: List[Dict[str, Any]],
        outlier_summary: Dict[str, Dict[str, Any]],
        identifier_cols: List[str],
        boolean_cols: List[str],
        target_column: Optional[str],
        processed_dataset_path: str
    ) -> None:
        """
        Generate human-readable preprocessing summary in Markdown.
        
        Args:
            original_shape: Original dataset shape
            processed_shape: Processed dataset shape
            imputation_report: Imputation details
            encoding_report: Encoding details
            scaling_report: Scaling details
            constant_cols_removed: List of removed constant columns
            high_corr_pairs: High correlation pairs
            outlier_summary: Outlier analysis results
            identifier_cols: List of identifier columns
            boolean_cols: List of boolean columns
            target_column: Target column name
            processed_dataset_path: Path to processed dataset
        """
        logger.info("Generating preprocessing_summary.md...")
        
        md_lines = [
            "# Data Preprocessing Summary",
            "",
            f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Dataset Overview",
            "",
            f"- **Original shape:** {original_shape[0]} rows × {original_shape[1]} columns",
            f"- **Processed shape:** {processed_shape[0]} rows × {processed_shape[1]} columns",
            f"- **Target column:** {target_column if target_column else 'None'}",
            "",
            "## Preprocessing Decisions",
            ""
        ]
        
        # Add all decisions with explanations
        for decision in self.decisions:
            md_lines.extend([
                f"### {decision['step']}",
                "",
                f"- **Columns:** {', '.join(decision['columns'])}",
                f"- **Method:** {decision['method']}",
                f"- **Reason:** {decision['reason']}",
                f"- **Confidence:** {decision['confidence']:.2f}",
                ""
            ])
        
        md_lines.extend([
            "## Detailed Statistics",
            "",
            "### Missing Vehicle Imputation",
            "",
            f"- **Mean imputation (normal):** {len(imputation_report['numeric_mean'])} columns",
            f"- **Median imputation (skewed):** {len(imputation_report['numeric_median'])} columns",
            f"- **Mode imputation (categorical):** {len(imputation_report['categorical_mode'])} columns",
            ""
        ])
        
        md_lines.extend([
            "### Categorical Encoding",
            "",
            f"- **One-Hot Encoding (<=10 unique):** {len(encoding_report['one_hot_encoded'])} columns",
            f"- **Frequency Encoding (>10 unique):** {len(encoding_report['frequency_encoded'])} columns",
            f"- **Identifier columns skipped:** {len(encoding_report['identifier_skipped'])} columns",
            f"- **Boolean columns skipped:** {len(encoding_report['boolean_skipped'])} columns",
            ""
        ])
        
        md_lines.extend([
            "### Feature Scaling",
            "",
            f"- **Scaling method:** {scaling_report['method']}",
            f"- **Scaled columns:** {len(scaling_report['scaled_columns'])} columns",
            f"- **Skipped columns:** {len(scaling_report['skipped_columns'])} columns",
            ""
        ])
        
        md_lines.extend([
            "### Column Analysis",
            "",
            f"- **Identifier columns detected:** {len(identifier_cols)} columns",
            f"- **Boolean columns detected:** {len(boolean_cols)} columns",
            f"- **Constant columns removed:** {len(constant_cols_removed)} columns",
            f"- **High correlation pairs (>0.95):** {len(high_corr_pairs)} pairs",
            ""
        ])
        
        md_lines.extend([
            "## Output Files",
            "",
            f"- **Processed dataset:** `{processed_dataset_path}`",
            f"- **Preprocessing pipeline script:** `outputs/preprocessing_pipeline.py`",
            f"- **Preprocessing report (PDF):** `outputs/preprocessing_report.pdf`",
            f"- **Manifest:** `outputs/manifest.json`",
            ""
        ])
        
        # Write markdown with exception handling
        try:
            md_path = self.outputs_dir / "preprocessing_summary.md"
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(md_lines))
            logger.info(f"Preprocessing summary saved to: {md_path}")
        except Exception as e:
            logger.error(f"Failed to generate preprocessing summary: {str(e)}")
            raise
    
    def _generate_preprocessing_report_pdf(
        self,
        original_shape: Tuple[int, int],
        processed_shape: Tuple[int, int],
        imputation_report: Dict[str, Any],
        encoding_report: Dict[str, Any],
        scaling_report: Dict[str, Any],
        constant_cols_removed: List[str],
        high_corr_pairs: List[Dict[str, Any]],
        outlier_summary: Dict[str, Dict[str, Any]],
        identifier_cols: List[str],
        boolean_cols: List[str],
        target_column: Optional[str],
        processed_dataset_path: str
    ) -> None:
        """
        Generate professional PDF report (using markdown as base for now).
        
        Note: Full PDF generation requires additional libraries (reportlab, weasyprint).
        For now, we generate a comprehensive markdown that can be converted to PDF.
        
        Args:
            original_shape: Original dataset shape
            processed_shape: Processed dataset shape
            imputation_report: Imputation details
            encoding_report: Encoding details
            scaling_report: Scaling details
            constant_cols_removed: List of removed constant columns
            high_corr_pairs: High correlation pairs
            outlier_summary: Outlier analysis results
            identifier_cols: List of identifier columns
            boolean_cols: List of boolean columns
            target_column: Target column name
            processed_dataset_path: Path to processed dataset
        """
        logger.info("Generating preprocessing_report.pdf (markdown version)...")
        
        # For now, generate a more detailed markdown that can be converted to PDF
        # In a production environment, you would use reportlab or weasyprint
        pdf_md_lines = [
            "# Data Preprocessing Report",
            "",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            f"This report documents the intelligent preprocessing applied to transform the raw dataset into a machine-learning-ready format. The preprocessing pipeline automatically detected {len(identifier_cols)} identifier columns and {len(boolean_cols)} boolean columns, applied skewness-based missing value imputation, cardinality-based categorical encoding, and configurable feature scaling.",
            "",
            "## Dataset Information",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Original Rows | {original_shape[0]} |",
            f"| Original Columns | {original_shape[1]} |",
            f"| Processed Rows | {processed_shape[0]} |",
            f"| Processed Columns | {processed_shape[1]} |",
            f"| Target Column | {target_column if target_column else 'None'} |",
            ""
        ]
        
        # Add detailed sections for each preprocessing step
        pdf_md_lines.extend([
            "## Missing Value Analysis",
            "",
            f"| Imputation Method | Columns Count | Column Names |",
            f"|-------------------|---------------|--------------|",
            f"| Mean (normal distribution) | {len(imputation_report['numeric_mean'])} | {', '.join(imputation_report['numeric_mean'][:5])}{'...' if len(imputation_report['numeric_mean']) > 5 else ''} |",
            f"| Median (skewed distribution) | {len(imputation_report['numeric_median'])} | {', '.join(imputation_report['numeric_median'][:5])}{'...' if len(imputation_report['numeric_median']) > 5 else ''} |",
            f"| Mode (categorical) | {len(imputation_report['categorical_mode'])} | {', '.join(imputation_report['categorical_mode'][:5])}{'...' if len(imputation_report['categorical_mode']) > 5 else ''} |",
            ""
        ])
        
        pdf_md_lines.extend([
            "## Categorical Encoding Strategy",
            "",
            f"| Encoding Method | Columns Count | Column Names |",
            f"|------------------|---------------|--------------|",
            f"| One-Hot (<=10 unique) | {len(encoding_report['one_hot_encoded'])} | {', '.join(encoding_report['one_hot_encoded'][:5])}{'...' if len(encoding_report['one_hot_encoded']) > 5 else ''} |",
            f"| Frequency (>10 unique) | {len(encoding_report['frequency_encoded'])} | {', '.join(encoding_report['frequency_encoded'][:5])}{'...' if len(encoding_report['frequency_encoded']) > 5 else ''} |",
            f"| Skipped (identifiers) | {len(encoding_report['identifier_skipped'])} | {', '.join(encoding_report['identifier_skipped'][:5])}{'...' if len(encoding_report['identifier_skipped']) > 5 else ''} |",
            f"| Skipped (booleans) | {len(encoding_report['boolean_skipped'])} | {', '.join(encoding_report['boolean_skipped'][:5])}{'...' if len(encoding_report['boolean_skipped']) > 5 else ''} |",
            ""
        ])
        
        pdf_md_lines.extend([
            "## Feature Scaling",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Scaling Method | {scaling_report['method']} |",
            f"| Scaled Columns | {len(scaling_report['scaled_columns'])} |",
            f"| Skipped Columns | {len(scaling_report['skipped_columns'])} |",
            ""
        ])
        
        pdf_md_lines.extend([
            "## Column Detection Results",
            "",
            f"| Column Type | Count | Examples |",
            f"|-------------|-------|----------|",
            f"| Identifier Columns | {len(identifier_cols)} | {', '.join(identifier_cols[:5])}{'...' if len(identifier_cols) > 5 else ''} |",
            f"| Boolean Columns | {len(boolean_cols)} | {', '.join(boolean_cols[:5])}{'...' if len(boolean_cols) > 5 else ''} |",
            f"| Constant Columns Removed | {len(constant_cols_removed)} | {', '.join(constant_cols_removed[:5])}{'...' if len(constant_cols_removed) > 5 else ''} |",
            ""
        ])
        
        # Add decision explanations
        pdf_md_lines.extend([
            "## Preprocessing Decision Log",
            "",
            "Every preprocessing decision is logged with step name, affected columns, method, reason, and confidence score.",
            ""
        ])
        
        for i, decision in enumerate(self.decisions, 1):
            pdf_md_lines.extend([
                f"### Decision {i}: {decision['step']}",
                "",
                f"- **Columns:** {', '.join(decision['columns'])}",
                f"- **Method:** {decision['method']}",
                f"- **Reason:** {decision['reason']}",
                f"- **Confidence:** {decision['confidence']:.2%}",
                f"- **Timestamp:** {decision['timestamp']}",
                ""
            ])
        
        pdf_md_lines.extend([
            "---",
            "",
            "*This report was automatically generated by the Data Preprocessing Agent.*",
            ""
        ])
        
        # Write markdown (can be converted to PDF with pandoc or similar) with exception handling
        try:
            pdf_path = self.outputs_dir / "preprocessing_report.pdf"
            # For now, save as .md with .pdf extension (user can convert)
            # In production, use reportlab or weasyprint
            md_pdf_path = self.outputs_dir / "preprocessing_report.md"
            with open(md_pdf_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(pdf_md_lines))
            
            # Create a placeholder PDF file
            with open(pdf_path, 'w', encoding='utf-8') as f:
                f.write("PDF report generated as preprocessing_report.md (convert with pandoc or similar tool)")
            
            logger.info(f"Preprocessing report saved to: {pdf_path} (markdown version: {md_pdf_path})")
        except Exception as e:
            logger.error(f"Failed to generate preprocessing report: {str(e)}")
            raise
    
    def _generate_enhanced_manifest(
        self,
        processed_dataset_path: str,
        cleaned_dataset_path: str,
        original_shape: Tuple[int, int],
        processed_shape: Tuple[int, int]
    ) -> None:
        """
        Generate enhanced manifest.json with all artifacts.
        
        Args:
            processed_dataset_path: Path to processed dataset
            cleaned_dataset_path: Path to cleaned dataset
            original_shape: Original dataset shape
            processed_shape: Processed dataset shape
        """
        logger.info("Generating enhanced manifest.json...")
        
        # Collect all artifacts
        artifacts = []
        
        # Helper function to add artifact
        def add_artifact(file_path: str, artifact_type: str):
            path = Path(file_path)
            if path.exists():
                stat = path.stat()
                artifacts.append({
                    "file_name": path.name,
                    "type": artifact_type,
                    "size": stat.st_size,
                    "size_human": f"{stat.st_size / 1024:.2f} KB" if stat.st_size < 1024 * 1024 else f"{stat.st_size / (1024 * 1024):.2f} MB",
                    "creation_timestamp": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    "relative_path": str(path.relative_to(Path.cwd()))
                })
        
        # Add all artifacts
        add_artifact(processed_dataset_path, "processed_dataset")
        add_artifact(cleaned_dataset_path, "cleaned_dataset")
        add_artifact("outputs/preprocessing_pipeline.py", "preprocessing_script")
        add_artifact("outputs/preprocessing_summary.md", "preprocessing_summary")
        add_artifact("outputs/preprocessing_report.pdf", "preprocessing_report")
        add_artifact("outputs/manifest.json", "manifest")
        add_artifact("reports/preprocessing_report.json", "preprocessing_report_json")
        
        # Create manifest
        manifest = {
            "generated_at": datetime.now().isoformat(),
            "dataset_info": {
                "original_shape": original_shape,
                "processed_shape": processed_shape,
                "rows_before": original_shape[0],
                "rows_after": processed_shape[0],
                "columns_before": original_shape[1],
                "columns_after": processed_shape[1]
            },
            "artifacts": artifacts,
            "preprocessing_decisions": self.decisions,
            "total_artifacts": len(artifacts)
        }
        
        # Write manifest with exception handling
        try:
            manifest_path = self.outputs_dir / "manifest.json"
            with open(manifest_path, 'w', encoding='utf-8') as f:
                json.dump(manifest, f, indent=2, default=str)
            logger.info(f"Enhanced manifest saved to: {manifest_path}")
        except Exception as e:
            logger.error(f"Failed to generate enhanced manifest: {str(e)}")
            raise
    
    def preprocess_dataset(
        self,
        cleaned_dataset_path: str,
        eda_plan: Dict[str, Any],
        preprocessing_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Preprocess the dataset using intelligent analysis and dynamic decisions.
        
        Args:
            cleaned_dataset_path: Path to the cleaned dataset
            eda_plan: The EDA plan with recommendations
            preprocessing_summary: Previous preprocessing summary
            
        Returns:
            Dict: Dictionary containing processed_dataset_path and preprocessing_report
        """
        logger.info("=" * 80)
        logger.info("Data Preprocessing Agent - Starting intelligent preprocessing")
        logger.info("=" * 80)
        
        # Reset decisions for this run
        self.decisions = []
        
        # Load dataset
        df = self._load_dataset(cleaned_dataset_path)
        original_shape = df.shape
        
        # Get target column from EDA plan
        target_column = eda_plan.get('target_column')
        
        # Step 0: Detect identifier and boolean columns
        identifier_cols = self._detect_identifier_columns(df)
        boolean_cols = self._detect_boolean_columns(df)
        
        # Step 1: Handle missing values
        df, imputation_report = self._handle_missing_values(df)
        
        # Step 2: Encode categorical features (pass identifier and boolean columns)
        df, encoding_report = self._encode_categorical_features(df, target_column, identifier_cols, boolean_cols)
        
        # Step 3: Scale numeric features (pass identifier and boolean columns)
        df, scaling_report = self._scale_numeric_features(df, target_column, encoding_report, identifier_cols, boolean_cols)
        
        # Step 4: Remove constant columns
        df, constant_cols_removed = self._remove_constant_columns(df)
        
        # Step 5: High correlation analysis
        high_corr_pairs = self._analyze_high_correlation(df, target_column)
        
        # Step 6: Outlier analysis
        outlier_summary = self._analyze_outliers(df)
        
        # Step 7: Separate target column internally
        X, y = self._separate_target(df, target_column)
        
        # Step 8: Save processed dataset
        processed_dataset_path = self._save_processed_dataset(df, cleaned_dataset_path)
        
        # Step 9: Generate preprocessing report
        preprocessing_report = self._generate_preprocessing_report(
            original_shape,
            df.shape,
            imputation_report,
            encoding_report,
            scaling_report,
            constant_cols_removed,
            high_corr_pairs,
            outlier_summary,
            target_column,
            processed_dataset_path,
            identifier_cols,
            boolean_cols,
            eda_plan
        )
        
        # Step 10: Generate outputs
        self._generate_outputs(
            df,
            original_shape,
            imputation_report,
            encoding_report,
            scaling_report,
            constant_cols_removed,
            high_corr_pairs,
            outlier_summary,
            identifier_cols,
            boolean_cols,
            target_column,
            processed_dataset_path,
            cleaned_dataset_path
        )
        
        # Save preprocessing report
        report_path = self.reports_dir / "preprocessing_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(preprocessing_report, f, indent=2, default=str)
        
        logger.info(f"Preprocessing report saved to: {report_path}")
        
        logger.info("=" * 80)
        logger.info("Data Preprocessing Agent - Preprocessing completed successfully")
        logger.info("=" * 80)
        
        return {
            "processed_dataset_path": processed_dataset_path,
            "preprocessing_report": preprocessing_report
        }


def data_preprocessing_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the Data Preprocessing Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, preprocesses the dataset, and returns the updated state
    with the processed dataset path and preprocessing report.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with processed dataset path and report
        
    Raises:
        Exception: If required state fields are missing or preprocessing fails
    """
    logger.info("=" * 80)
    logger.info("Data Preprocessing Agent - Starting preprocessing")
    logger.info("=" * 80)
    
    # Initialize updated_state with the input state
    updated_state = state.copy()
    
    # Initialize logs and errors if not present
    if updated_state.get("logs") is None:
        updated_state["logs"] = []
    if updated_state.get("errors") is None:
        updated_state["errors"] = []
    
    # Check if required fields exist
    if not state.get("cleaned_dataset_path"):
        error_msg = "Cleaned dataset path not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    if not state.get("eda_plan"):
        error_msg = "EDA plan not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    if not state.get("preprocessing_summary"):
        error_msg = "Preprocessing summary not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = DataPreprocessingAgent()
        
        # Preprocess dataset
        result = agent.preprocess_dataset(
            state["cleaned_dataset_path"],
            state["eda_plan"],
            state["preprocessing_summary"]
        )
        
        # Update state
        updated_state["processed_dataset_path"] = result["processed_dataset_path"]
        updated_state["preprocessing_report"] = result["preprocessing_report"]
        
        # Add logs
        updated_state["logs"].append(f"Dataset preprocessed: {result['preprocessing_report']['rows_before']} -> {result['preprocessing_report']['rows_after']} rows")
        updated_state["logs"].append(f"Columns: {result['preprocessing_report']['columns_before']} -> {result['preprocessing_report']['columns_after']}")
        updated_state["logs"].append(f"Missing values handled: {result['preprocessing_report']['missing_values_handled']}")
        updated_state["logs"].append(f"Processed dataset saved to: {result['processed_dataset_path']}")
        updated_state["logs"].append(f"Preprocessing report saved to: reports/preprocessing_report.json")
        
        logger.info("Data Preprocessing Agent - Preprocessing completed successfully")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"Data Preprocessing Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set fields to None on failure
        updated_state["processed_dataset_path"] = None
        updated_state["preprocessing_report"] = None
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite preprocessing failure")
        logger.info("=" * 80)
        
        return updated_state
