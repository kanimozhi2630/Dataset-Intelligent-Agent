"""
Intelligent EDA Planner Agent

This agent analyzes the cleaned dataset and creates an intelligent EDA plan.
It infers the problem type, target column, and recommends visualizations,
preprocessing steps, and statistical analyses.

The agent:
- Loads the cleaned dataset
- Infers problem type (Classification, Regression, Clustering, Time Series, Forecasting)
- Identifies target column using user query, common names, and preprocessing summary
- Generates feature summary (numeric, categorical, boolean, datetime)
- Recommends relevant visualizations
- Recommends preprocessing techniques
- Recommends statistical analyses
- Saves the EDA plan to reports/eda_plan.json
"""

import logging
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EDAPlanner:
    """
    Agent for creating intelligent EDA plans.
    
    This agent analyzes datasets, infers problem types and target columns,
    and generates comprehensive EDA plans with visualization, preprocessing,
    and statistical analysis recommendations.
    """
    
    # Common target column names to look for
    COMMON_TARGET_NAMES = [
        'target', 'label', 'class', 'outcome', 'diagnosis', 'survived',
        'heartdisease', 'heart_disease', 'price', 'salary', 'income',
        'sales', 'revenue', 'profit', 'score', 'grade', 'rating',
        'default', 'churn', 'fraud', 'disease', 'cancer', 'diabetes',
        'prediction', 'result', 'status', 'category', 'type'
    ]
    
    # Keywords for different problem types
    PROBLEM_TYPE_KEYWORDS = {
        'classification': [
            'classify', 'classification', 'predict class', 'category', 'type',
            'diagnosis', 'disease', 'fraud', 'churn', 'default', 'survived',
            'heart disease', 'cancer', 'spam', 'sentiment', 'binary',
            'multiclass', 'detection'
        ],
        'regression': [
            'regression', 'predict price', 'price prediction', 'predict value',
            'estimate', 'salary', 'salary prediction', 'income', 'income prediction',
            'sales', 'sales prediction', 'revenue', 'revenue prediction',
            'profit', 'score', 'score prediction', 'cost', 'cost prediction',
            'demand', 'demand prediction', 'value', 'value prediction',
            'prediction'  # Default to regression if numeric target
        ],
        'clustering': [
            'cluster', 'group', 'segment', 'unsupervised', 'pattern',
            'similar', 'grouping'
        ],
        'time_series': [
            'time series', 'temporal', 'trend', 'seasonal', 'over time',
            'historical'
        ],
        'forecasting': [
            'forecast', 'forecasting', 'predict future', 'future values',
            'time series forecast', 'monthly', 'daily', 'weekly', 'yearly',
            'next month', 'next year'
        ]
    }
    
    def __init__(self):
        """
        Initialize the EDA Planner Agent.
        """
        logger.info("Initializing EDAPlanner")
        
        # Create reports directory
        self.reports_dir = Path("reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("EDAPlanner initialized successfully")
    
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
    
    def _infer_problem_type(self, user_query: str, df: pd.DataFrame, target_column: Optional[str]) -> str:
        """
        Infer the problem type from user query and dataset characteristics.
        
        Args:
            user_query: The user's original query
            df: The dataset
            target_column: The identified target column (if any)
            
        Returns:
            str: Inferred problem type
        """
        logger.info("Inferring problem type...")
        
        query_lower = user_query.lower()
        
        # Priority 1: Check for explicit forecasting keywords (only these indicate forecasting)
        forecasting_keywords = self.PROBLEM_TYPE_KEYWORDS['forecasting']
        for keyword in forecasting_keywords:
            if keyword in query_lower:
                logger.info(f"Inferred problem type from explicit forecasting keyword: forecasting")
                return 'forecasting'
        
        # Priority 2: Check for classification keywords
        classification_keywords = self.PROBLEM_TYPE_KEYWORDS['classification']
        for keyword in classification_keywords:
            if keyword in query_lower:
                logger.info(f"Inferred problem type from classification keyword: classification")
                return 'classification'
        
        # Priority 3: Check for regression keywords
        regression_keywords = self.PROBLEM_TYPE_KEYWORDS['regression']
        for keyword in regression_keywords:
            if keyword in query_lower:
                logger.info(f"Inferred problem type from regression keyword: regression")
                return 'regression'
        
        # Priority 4: If target column exists and is numeric with "prediction" in query, default to regression
        if target_column and target_column in df.columns:
            target_data = df[target_column]
            if pd.api.types.is_numeric_dtype(target_data) and 'prediction' in query_lower:
                logger.info(f"Inferred problem type: regression (numeric target with 'prediction' in query)")
                return 'regression'
        
        # Priority 5: Infer from target column characteristics
        if target_column and target_column in df.columns:
            target_data = df[target_column]
            unique_count = target_data.nunique()
            
            # Classification: few unique values (typically < 20 for binary/multiclass)
            if unique_count <= 20 and target_data.dtype == 'object':
                logger.info(f"Inferred problem type from target (categorical): classification")
                return 'classification'
            
            # Regression: many unique values and numeric
            if unique_count > 20 and pd.api.types.is_numeric_dtype(target_data):
                logger.info(f"Inferred problem type from target (numeric): regression")
                return 'regression'
        
        # Default to classification if no clear signal
        logger.info("Default problem type: classification")
        return 'classification'
    
    def _infer_target_column(self, user_query: str, df: pd.DataFrame, preprocessing_summary: Dict[str, Any]) -> Optional[str]:
        """
        Infer the target column using improved priority-based strategy.
        
        Priority:
        1. Columns explicitly named: target, label, class, output
        2. Keywords: price, salary, income, score, fraud, disease, churn, heartdisease, survived, species, quality
        3. Last numeric column
        4. Default to None if ambiguous
        
        Args:
            user_query: The user's original query
            df: The dataset
            preprocessing_summary: Preprocessing summary from data cleaning
            
        Returns:
            Optional[str]: Inferred target column name or None
        """
        logger.info("Inferring target column...")
        
        query_lower = user_query.lower()
        
        # Priority 1: Columns explicitly named target, label, class, output
        explicit_target_names = ['target', 'label', 'class', 'output']
        for target_name in explicit_target_names:
            for col in df.columns:
                if target_name in col.lower():
                    logger.info(f"Inferred target from explicit name: {col}")
                    return col
        
        # Priority 2: Keywords in column names
        target_keywords = ['price', 'salary', 'income', 'score', 'fraud', 'disease', 'churn', 'heartdisease', 'survived', 'species', 'quality']
        for keyword in target_keywords:
            for col in df.columns:
                if keyword in col.lower():
                    logger.info(f"Inferred target from keyword: {col}")
                    return col
        
        # Priority 3: Check user query for target mentions
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in query_lower and col_lower in explicit_target_names:
                logger.info(f"Inferred target from query: {col}")
                return col
        
        # Priority 4: Last numeric column (common pattern in datasets)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            last_numeric = numeric_cols[-1]
            logger.info(f"Inferred target as last numeric column: {last_numeric}")
            return last_numeric
        
        # Priority 5: Last column overall (fallback)
        last_column = df.columns[-1]
        logger.info(f"Inferred target as last column: {last_column}")
        return last_column
    
    def _generate_feature_summary(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Generate feature summary by column type.
        
        Args:
            df: The dataset
            
        Returns:
            Dict: Feature summary by type
        """
        logger.info("Generating feature summary...")
        
        feature_summary = {
            'numeric': [],
            'categorical': [],
            'boolean': [],
            'datetime': []
        }
        
        for col in df.columns:
            dtype = df[col].dtype
            
            if pd.api.types.is_bool_dtype(dtype):
                feature_summary['boolean'].append(col)
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                feature_summary['datetime'].append(col)
            elif pd.api.types.is_numeric_dtype(dtype):
                feature_summary['numeric'].append(col)
            else:
                feature_summary['categorical'].append(col)
        
        logger.info(f"Feature summary: {feature_summary}")
        return feature_summary
    
    def _recommend_visualizations(self, problem_type: str, feature_summary: Dict[str, List[str]], target_column: Optional[str]) -> List[Dict[str, str]]:
        """
        Recommend relevant visualizations based on problem type and features.
        
        Ensures no duplicate visualization types are recommended.
        
        Args:
            problem_type: The inferred problem type
            feature_summary: Feature summary by type
            target_column: The target column (if any)
            
        Returns:
            List: Recommended visualizations with descriptions
        """
        logger.info("Generating visualization recommendations...")
        
        visualizations = []
        used_chart_types = set()
        
        # Always recommend target distribution if target exists
        if target_column:
            chart_type = 'Count Plot' if problem_type == 'classification' else 'Histogram'
            if chart_type not in used_chart_types:
                visualizations.append({
                    'type': 'Target Distribution',
                    'description': f'Distribution of {target_column} to understand class balance',
                    'chart_type': chart_type
                })
                used_chart_types.add(chart_type)
        
        # Numeric features - Histogram
        if feature_summary['numeric'] and 'Histogram' not in used_chart_types:
            visualizations.append({
                'type': 'Numeric Feature Distributions',
                'description': 'Histograms for all numeric features to understand distributions',
                'chart_type': 'Histogram'
            })
            used_chart_types.add('Histogram')
        
        # Correlation Heatmap
        if len(feature_summary['numeric']) > 1 and 'Heatmap' not in used_chart_types:
            visualizations.append({
                'type': 'Correlation Heatmap',
                'description': 'Correlation matrix to identify relationships between numeric features',
                'chart_type': 'Heatmap'
            })
            used_chart_types.add('Heatmap')
        
        # Categorical features - Count Plot
        if feature_summary['categorical'] and 'Count Plot' not in used_chart_types:
            visualizations.append({
                'type': 'Categorical Feature Counts',
                'description': 'Count plots for categorical features to understand value distribution',
                'chart_type': 'Count Plot'
            })
            used_chart_types.add('Count Plot')
        
        # Target vs Numeric Features - Box Plot or Scatter Plot
        if target_column and feature_summary['numeric']:
            chart_type = 'Box Plot' if problem_type == 'classification' else 'Scatter Plot'
            if chart_type not in used_chart_types:
                visualizations.append({
                    'type': 'Target vs Numeric Features',
                    'description': f'Box plots or violin plots showing {target_column} distribution across numeric features',
                    'chart_type': chart_type
                })
                used_chart_types.add(chart_type)
        
        # Missing Value Heatmap
        if 'Missing Value Heatmap' not in used_chart_types:
            visualizations.append({
                'type': 'Missing Value Analysis',
                'description': 'Heatmap showing missing value patterns across features',
                'chart_type': 'Missing Value Heatmap'
            })
            used_chart_types.add('Missing Value Heatmap')
        
        # Outlier detection - Box Plot (only if not already used)
        if feature_summary['numeric'] and 'Box Plot' not in used_chart_types:
            visualizations.append({
                'type': 'Outlier Detection',
                'description': 'Box plots to identify outliers in numeric features',
                'chart_type': 'Box Plot'
            })
            used_chart_types.add('Box Plot')
        
        # Violin Plot (only if not already used)
        if feature_summary['numeric'] and 'Violin Plot' not in used_chart_types:
            visualizations.append({
                'type': 'Violin Plot',
                'description': 'Violin plots to visualize distribution and outliers of numeric features',
                'chart_type': 'Violin Plot'
            })
            used_chart_types.add('Violin Plot')
        
        logger.info(f"Recommended {len(visualizations)} unique visualizations")
        logger.info(f"No duplicate visualizations generated")
        
        return visualizations
    
    def _recommend_preprocessing(self, problem_type: str, feature_summary: Dict[str, List[str]], target_column: Optional[str]) -> List[Dict[str, str]]:
        """
        Recommend preprocessing techniques based on problem type and features.
        
        Args:
            problem_type: The inferred problem type
            feature_summary: Feature summary by type
            target_column: The target column (if any)
            
        Returns:
            List: Recommended preprocessing techniques with descriptions
        """
        logger.info("Generating preprocessing recommendations...")
        
        preprocessing = []
        
        # Categorical encoding
        if feature_summary['categorical']:
            for col in feature_summary['categorical']:
                unique_count = len(feature_summary['categorical'])
                if unique_count <= 10:
                    preprocessing.append({
                        'technique': 'Label Encoding',
                        'description': f'Encode {col} using label encoding for ordinal categories',
                        'columns': feature_summary['categorical']
                    })
                else:
                    preprocessing.append({
                        'technique': 'One-Hot Encoding',
                        'description': f'Encode {col} using one-hot encoding for nominal categories',
                        'columns': feature_summary['categorical']
                    })
        
        # Numeric scaling
        if feature_summary['numeric']:
            preprocessing.append({
                'technique': 'Standard Scaling',
                'description': 'Standardize numeric features using StandardScaler for algorithms sensitive to scale',
                'columns': feature_summary['numeric']
            })
        
        # Missing value imputation
        preprocessing.append({
            'technique': 'Missing Value Imputation',
            'description': 'Handle missing values using mean/median for numeric and mode for categorical',
            'columns': 'All columns with missing values'
        })
        
        # Outlier detection
        if feature_summary['numeric']:
            preprocessing.append({
                'technique': 'Outlier Detection',
                'description': 'Identify and handle outliers using IQR or Z-score methods',
                'columns': feature_summary['numeric']
            })
        
        # Target encoding for classification
        if problem_type == 'classification' and target_column and feature_summary['categorical']:
            preprocessing.append({
                'technique': 'Target Encoding',
                'description': f'Encode categorical features based on {target_column} mean for high-cardinality features',
                'columns': feature_summary['categorical']
            })
        
        logger.info(f"Recommended {len(preprocessing)} preprocessing techniques")
        return preprocessing
    
    def _recommend_statistical_analysis(self, problem_type: str, feature_summary: Dict[str, List[str]], target_column: Optional[str]) -> List[Dict[str, str]]:
        """
        Recommend statistical analyses based on problem type and features.
        
        For Regression: Residual Analysis, Correlation Matrix, Distribution Analysis, Outlier Analysis, Scatter plots, Regression plots
        For Classification: Target Distribution, Confusion Matrix preparation, Class Balance, Feature Importance preparation
        
        Args:
            problem_type: The inferred problem type
            feature_summary: Feature summary by type
            target_column: The target column (if any)
            
        Returns:
            List: Recommended statistical analyses with descriptions
        """
        logger.info("Generating statistical analysis recommendations...")
        
        analyses = []
        
        if problem_type == 'regression':
            # Regression-specific analyses
            analyses.append({
                'analysis': 'Correlation Matrix',
                'description': 'Compute correlation matrix to identify relationships between features and target'
            })
            
            analyses.append({
                'analysis': 'Distribution Analysis',
                'description': 'Analyze distributions of numeric features to check normality'
            })
            
            analyses.append({
                'analysis': 'Outlier Analysis',
                'description': 'Identify outliers using IQR or Z-score methods'
            })
            
            if target_column and feature_summary['numeric']:
                analyses.append({
                    'analysis': 'Scatter Plot Analysis',
                    'description': f'Generate scatter plots of {target_column} vs other numeric features'
                })
            
            analyses.append({
                'analysis': 'Residual Analysis',
                'description': 'Prepare for residual analysis to check model assumptions'
            })
            
            analyses.append({
                'analysis': 'Regression Plot Preparation',
                'description': 'Prepare regression plots to visualize relationships'
            })
            
        elif problem_type == 'classification':
            # Classification-specific analyses
            if target_column:
                analyses.append({
                    'analysis': 'Target Distribution',
                    'description': f'Analyze distribution of {target_column} to check class balance'
                })
                
                analyses.append({
                    'analysis': 'Class Balance Analysis',
                    'description': 'Check for class imbalance and recommend balancing techniques'
                })
            
            analyses.append({
                'analysis': 'Feature Importance Preparation',
                'description': 'Prepare for feature importance analysis using statistical tests'
            })
            
            analyses.append({
                'analysis': 'Confusion Matrix Preparation',
                'description': 'Prepare for confusion matrix analysis for model evaluation'
            })
            
            if feature_summary['numeric']:
                analyses.append({
                    'analysis': 'ANOVA Analysis',
                    'description': 'Perform ANOVA to test significance of numeric features'
                })
            
            if feature_summary['categorical']:
                analyses.append({
                    'analysis': 'Chi-Square Test',
                    'description': 'Perform chi-square tests for categorical feature significance'
                })
            
        else:
            # Generic analyses for other problem types (forecasting, clustering, etc.)
            analyses.append({
                'analysis': 'Descriptive Statistics',
                'description': 'Compute descriptive statistics for all features'
            })
            
            analyses.append({
                'analysis': 'Correlation Analysis',
                'description': 'Analyze correlations between features'
            })
            
            analyses.append({
                'analysis': 'Distribution Analysis',
                'description': 'Analyze feature distributions'
            })
        
        logger.info(f"Recommended {len(analyses)} statistical analyses")
        return analyses
    
    def create_eda_plan(
        self,
        user_query: str,
        cleaned_dataset_path: str,
        preprocessing_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create a comprehensive EDA plan.
        
        Args:
            user_query: The user's original query
            cleaned_dataset_path: Path to the cleaned dataset
            preprocessing_summary: Preprocessing summary from data cleaning
            
        Returns:
            Dict: Complete EDA plan
        """
        logger.info("=" * 80)
        logger.info("EDA Planner - Creating EDA plan")
        logger.info("=" * 80)
        
        # Load dataset
        df = self._load_dataset(cleaned_dataset_path)
        
        # Infer target column
        target_column = self._infer_target_column(user_query, df, preprocessing_summary)
        
        # Infer problem type
        problem_type = self._infer_problem_type(user_query, df, target_column)
        
        # Generate feature summary
        feature_summary = self._generate_feature_summary(df)
        
        # Recommend visualizations
        visualizations = self._recommend_visualizations(problem_type, feature_summary, target_column)
        
        # Recommend preprocessing
        preprocessing = self._recommend_preprocessing(problem_type, feature_summary, target_column)
        
        # Recommend statistical analyses
        statistical_analyses = self._recommend_statistical_analysis(problem_type, feature_summary, target_column)
        
        # Create EDA plan
        eda_plan = {
            'dataset_type': 'tabular',
            'problem_type': problem_type,
            'target_column': target_column,
            'feature_summary': feature_summary,
            'dataset_shape': {
                'rows': len(df),
                'columns': len(df.columns)
            },
            'recommended_visualizations': visualizations,
            'recommended_preprocessing': preprocessing,
            'recommended_statistical_analyses': statistical_analyses,
            'user_query': user_query,
            'cleaned_dataset_path': cleaned_dataset_path
        }
        
        logger.info("=" * 80)
        logger.info("EDA Planner - EDA plan created successfully")
        logger.info("=" * 80)
        
        return eda_plan
    
    def save_eda_plan(self, eda_plan: Dict[str, Any]) -> str:
        """
        Save the EDA plan to a JSON file.
        
        Args:
            eda_plan: The EDA plan to save
            
        Returns:
            str: Path to the saved EDA plan
        """
        logger.info("Saving EDA plan...")
        
        output_path = self.reports_dir / "eda_plan.json"
        
        with open(output_path, 'w') as f:
            json.dump(eda_plan, f, indent=2, default=str)
        
        logger.info(f"EDA plan saved to: {output_path}")
        return str(output_path.absolute())


def eda_planner_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the EDA Planner Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, creates an EDA plan, and returns the updated state
    with the EDA plan.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with EDA plan
        
    Raises:
        Exception: If required state fields are missing or planning fails
    """
    logger.info("=" * 80)
    logger.info("EDA Planner - Starting EDA planning")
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
    
    if not state.get("preprocessing_summary"):
        error_msg = "Preprocessing summary not found in state"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        raise Exception(error_msg)
    
    try:
        # Initialize the agent
        agent = EDAPlanner()
        
        # Create EDA plan
        eda_plan = agent.create_eda_plan(
            state["user_query"],
            state["cleaned_dataset_path"],
            state["preprocessing_summary"]
        )
        
        # Save EDA plan
        plan_path = agent.save_eda_plan(eda_plan)
        
        # Update state
        updated_state["eda_plan"] = eda_plan
        
        # Add logs
        updated_state["logs"].append(f"EDA plan created: {eda_plan['problem_type']}")
        updated_state["logs"].append(f"Target column: {eda_plan['target_column']}")
        updated_state["logs"].append(f"EDA plan saved to: {plan_path}")
        
        logger.info("EDA Planner - EDA planning completed successfully")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"EDA Planner failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set field to None on failure
        updated_state["eda_plan"] = None
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite EDA planning failure")
        logger.info("=" * 80)
        
        return updated_state
