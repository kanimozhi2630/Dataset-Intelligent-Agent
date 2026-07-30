"""
EDA Execution Agent

This agent executes the EDA plan by generating visualizations and statistical summaries.
It reads the cleaned dataset, creates the recommended charts, saves them to reports/plots/,
and generates a comprehensive EDA summary.

The agent:
- Loads the cleaned dataset
- Executes visualization recommendations from the EDA plan
- Saves charts as PNG files
- Generates statistical summary
- Saves EDA summary to reports/eda_summary.json
"""

import logging
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

from graph.state import DatasetIntelligenceState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EDAExecutionAgent:
    """
    Agent for executing EDA plans and generating visualizations.
    
    This agent reads the cleaned dataset, executes the EDA plan recommendations,
    generates visualizations using matplotlib, and creates a comprehensive EDA summary.
    """
    
    def __init__(self):
        """
        Initialize the EDA Execution Agent.
        """
        logger.info("Initializing EDAExecutionAgent")
        
        # Create reports and plots directories
        self.reports_dir = Path("reports")
        self.plots_dir = Path("reports/plots")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Set matplotlib style
        plt.style.use('default')
        
        logger.info("EDAExecutionAgent initialized successfully")
    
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
    
    def _generate_histogram(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate histogram for numeric columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating histogram for columns: {columns}")
        
        fig, axes = plt.subplots(len(columns), 1, figsize=(10, 6 * len(columns)))
        if len(columns) == 1:
            axes = [axes]
        
        for idx, col in enumerate(columns):
            if col in df.columns:
                axes[idx].hist(df[col].dropna(), bins=30, edgecolor='black')
                axes[idx].set_title(f'{col} Distribution')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Frequency')
        
        plt.tight_layout()
        
        filename = f"histogram_{'_'.join(columns[:3])}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Histogram saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_box_plot(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate box plot for numeric columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating box plot for columns: {columns}")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        numeric_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        
        if numeric_cols:
            df[numeric_cols].boxplot(ax=ax)
            ax.set_title(title)
            ax.set_ylabel('Value')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        filename = f"boxplot_{'_'.join(columns[:3])}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Box plot saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_count_plot(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate count plot for categorical columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating count plot for columns: {columns}")
        
        fig, axes = plt.subplots(len(columns), 1, figsize=(10, 6 * len(columns)))
        if len(columns) == 1:
            axes = [axes]
        
        for idx, col in enumerate(columns):
            if col in df.columns:
                value_counts = df[col].value_counts()
                axes[idx].bar(value_counts.index, value_counts.values)
                axes[idx].set_title(f'{col} Count Distribution')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Count')
                axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        filename = f"countplot_{'_'.join(columns[:3])}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Count plot saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_correlation_heatmap(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate correlation heatmap for numeric columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info("Generating correlation heatmap")
        
        numeric_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) < 2:
            logger.warning("Not enough numeric columns for correlation heatmap")
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        correlation_matrix = df[numeric_cols].corr()
        
        im = ax.imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
        
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
        ax.set_yticklabels(numeric_cols)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation')
        
        # Add correlation values
        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                text = ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title(title)
        plt.tight_layout()
        
        filename = "correlation_heatmap.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Correlation heatmap saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_scatter_plot(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate scatter plot for numeric columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating scatter plot for columns: {columns}")
        
        numeric_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) < 2:
            logger.warning("Not enough numeric columns for scatter plot")
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        x_col = numeric_cols[0]
        y_col = numeric_cols[1]
        
        ax.scatter(df[x_col], df[y_col], alpha=0.5)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title)
        
        plt.tight_layout()
        
        filename = f"scatter_{x_col}_{y_col}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Scatter plot saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_violin_plot(self, df: pd.DataFrame, columns: List[str], title: str) -> str:
        """
        Generate violin plot for numeric columns.
        
        Args:
            df: The dataset
            columns: List of column names
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating violin plot for columns: {columns}")
        
        numeric_cols = [col for col in columns if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
        
        if not numeric_cols:
            logger.warning("No numeric columns for violin plot")
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Prepare data for violin plot
        data_to_plot = [df[col].dropna().values for col in numeric_cols]
        
        parts = ax.violinplot(data_to_plot, positions=range(len(numeric_cols)), showmeans=True, showmedians=True)
        
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
        ax.set_title(title)
        ax.set_ylabel('Value')
        
        plt.tight_layout()
        
        filename = f"violin_{'_'.join(columns[:3])}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Violin plot saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_target_distribution(self, df: pd.DataFrame, target_column: str, title: str) -> str:
        """
        Generate target distribution plot.
        
        Args:
            df: The dataset
            target_column: Target column name
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info(f"Generating target distribution for: {target_column}")
        
        if target_column not in df.columns:
            logger.warning(f"Target column {target_column} not found")
            return ""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if pd.api.types.is_numeric_dtype(df[target_column]) and df[target_column].nunique() <= 10:
            # Categorical numeric - use bar plot
            value_counts = df[target_column].value_counts()
            ax.bar(value_counts.index, value_counts.values)
            ax.set_xlabel(target_column)
            ax.set_ylabel('Count')
        elif pd.api.types.is_numeric_dtype(df[target_column]):
            # Continuous numeric - use histogram
            ax.hist(df[target_column].dropna(), bins=30, edgecolor='black')
            ax.set_xlabel(target_column)
            ax.set_ylabel('Frequency')
        else:
            # Categorical - use bar plot
            value_counts = df[target_column].value_counts()
            ax.bar(value_counts.index, value_counts.values)
            ax.set_xlabel(target_column)
            ax.set_ylabel('Count')
            ax.tick_params(axis='x', rotation=45)
        
        ax.set_title(title)
        plt.tight_layout()
        
        filename = f"target_distribution_{target_column}.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Target distribution saved to: {output_path}")
        return str(output_path.absolute())
    
    def _generate_missing_value_heatmap(self, df: pd.DataFrame, title: str) -> str:
        """
        Generate missing value heatmap.
        
        Args:
            df: The dataset
            title: Chart title
            
        Returns:
            str: Path to saved plot
        """
        logger.info("Generating missing value heatmap")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create binary matrix of missing values
        missing_matrix = df.isnull().astype(int)
        
        im = ax.imshow(missing_matrix.T, cmap='YlOrRd', aspect='auto')
        
        ax.set_yticks(range(len(df.columns)))
        ax.set_yticklabels(df.columns)
        ax.set_xlabel('Row Index')
        ax.set_ylabel('Column')
        ax.set_title(title)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Missing (1) / Present (0)')
        
        plt.tight_layout()
        
        filename = "missing_value_heatmap.png"
        output_path = self.plots_dir / filename
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Missing value heatmap saved to: {output_path}")
        return str(output_path.absolute())
    
    def _execute_visualizations(self, df: pd.DataFrame, eda_plan: Dict[str, Any]) -> List[str]:
        """
        Execute visualization recommendations from EDA plan.
        
        Args:
            df: The dataset
            eda_plan: The EDA plan containing visualization recommendations
            
        Returns:
            List: Paths to generated plots
        """
        logger.info("Executing visualizations...")
        
        generated_plots = []
        feature_summary = eda_plan.get('feature_summary', {})
        target_column = eda_plan.get('target_column')
        
        for viz in eda_plan.get('recommended_visualizations', []):
            viz_type = viz.get('type', '')
            description = viz.get('description', '')
            chart_type = viz.get('chart_type', '')
            
            try:
                if 'Histogram' in viz_type or chart_type == 'Histogram':
                    numeric_cols = feature_summary.get('numeric', [])
                    if numeric_cols:
                        plot_path = self._generate_histogram(df, numeric_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Box Plot' in viz_type or chart_type == 'Box Plot':
                    numeric_cols = feature_summary.get('numeric', [])
                    if numeric_cols:
                        plot_path = self._generate_box_plot(df, numeric_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Count Plot' in viz_type or chart_type == 'Count Plot':
                    categorical_cols = feature_summary.get('categorical', [])
                    if categorical_cols:
                        plot_path = self._generate_count_plot(df, categorical_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Correlation Heatmap' in viz_type or chart_type == 'Heatmap':
                    numeric_cols = feature_summary.get('numeric', [])
                    if numeric_cols:
                        plot_path = self._generate_correlation_heatmap(df, numeric_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Scatter Plot' in viz_type or chart_type == 'Scatter Plot':
                    numeric_cols = feature_summary.get('numeric', [])
                    if numeric_cols:
                        plot_path = self._generate_scatter_plot(df, numeric_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Violin Plot' in viz_type or chart_type == 'Violin Plot':
                    numeric_cols = feature_summary.get('numeric', [])
                    if numeric_cols:
                        plot_path = self._generate_violin_plot(df, numeric_cols, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Target Distribution' in viz_type:
                    if target_column:
                        plot_path = self._generate_target_distribution(df, target_column, description)
                        if plot_path:
                            generated_plots.append(plot_path)
                
                elif 'Missing Value' in viz_type:
                    plot_path = self._generate_missing_value_heatmap(df, description)
                    if plot_path:
                        generated_plots.append(plot_path)
                
            except Exception as e:
                logger.error(f"Failed to generate {viz_type}: {str(e)}")
                continue
        
        logger.info(f"Generated {len(generated_plots)} plots")
        return generated_plots
    
    def _generate_eda_summary(self, df: pd.DataFrame, eda_plan: Dict[str, Any], generated_plots: List[str]) -> Dict[str, Any]:
        """
        Generate comprehensive EDA summary.
        
        Args:
            df: The dataset
            eda_plan: The EDA plan
            generated_plots: List of generated plot paths
            
        Returns:
            Dict: EDA summary
        """
        logger.info("Generating EDA summary...")
        
        feature_summary = eda_plan.get('feature_summary', {})
        
        eda_summary = {
            'dataset_shape': {
                'rows': len(df),
                'columns': len(df.columns)
            },
            'target_column': eda_plan.get('target_column'),
            'problem_type': eda_plan.get('problem_type'),
            'numeric_columns': feature_summary.get('numeric', []),
            'categorical_columns': feature_summary.get('categorical', []),
            'boolean_columns': feature_summary.get('boolean', []),
            'datetime_columns': feature_summary.get('datetime', []),
            'missing_values': df.isnull().sum().to_dict(),
            'total_missing_values': int(df.isnull().sum().sum()),
            'duplicate_rows': int(df.duplicated().sum()),
            'memory_usage_mb': float(df.memory_usage(deep=True).sum() / (1024 * 1024)),
            'charts_generated': len(generated_plots),
            'chart_paths': generated_plots,
            'plots_directory': str(self.plots_dir.absolute())
        }
        
        logger.info(f"EDA summary generated: {eda_summary['charts_generated']} charts")
        return eda_summary
    
    def execute_eda(self, cleaned_dataset_path: str, eda_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the EDA plan by generating visualizations and summary.
        
        Args:
            cleaned_dataset_path: Path to the cleaned dataset
            eda_plan: The EDA plan to execute
            
        Returns:
            Dict: Dictionary containing eda_summary and reports
        """
        logger.info("=" * 80)
        logger.info("EDA Execution Agent - Starting EDA execution")
        logger.info("=" * 80)
        
        # Load dataset
        df = self._load_dataset(cleaned_dataset_path)
        
        # Execute visualizations
        generated_plots = self._execute_visualizations(df, eda_plan)
        
        # Generate EDA summary
        eda_summary = self._generate_eda_summary(df, eda_plan, generated_plots)
        
        # Save EDA summary
        summary_path = self.reports_dir / "eda_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(eda_summary, f, indent=2, default=str)
        
        logger.info(f"EDA summary saved to: {summary_path}")
        
        logger.info("=" * 80)
        logger.info("EDA Execution Agent - EDA execution completed successfully")
        logger.info("=" * 80)
        
        return {
            "eda_summary": eda_summary,
            "reports": generated_plots
        }


def eda_execution_node(state: DatasetIntelligenceState) -> DatasetIntelligenceState:
    """
    LangGraph node function for the EDA Execution Agent.
    
    This function serves as the node in the LangGraph workflow. It takes
    the current state, executes the EDA plan, and returns the updated state
    with the EDA summary and reports.
    
    Args:
        state: The current LangGraph shared state
        
    Returns:
        DatasetIntelligenceState: The updated state with EDA summary and reports
        
    Raises:
        Exception: If required state fields are missing or execution fails
    """
    logger.info("=" * 80)
    logger.info("EDA Execution Agent - Starting EDA execution")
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
    
    try:
        # Initialize the agent
        agent = EDAExecutionAgent()
        
        # Execute EDA
        result = agent.execute_eda(state["cleaned_dataset_path"], state["eda_plan"])
        
        # Update state
        updated_state["eda_summary"] = result["eda_summary"]
        updated_state["reports"] = result["reports"]
        
        # Add logs
        updated_state["logs"].append(f"EDA execution completed: {result['eda_summary']['charts_generated']} charts generated")
        updated_state["logs"].append(f"EDA summary saved to: reports/eda_summary.json")
        updated_state["logs"].append(f"Plots saved to: reports/plots/")
        
        logger.info("EDA Execution Agent - EDA execution completed successfully")
        logger.info("=" * 80)
        
        return updated_state
        
    except Exception as e:
        error_msg = f"EDA Execution Agent failed: {str(e)}"
        logger.error(error_msg)
        updated_state["errors"].append(error_msg)
        
        # Set fields to None on failure
        updated_state["eda_summary"] = None
        updated_state["reports"] = []
        
        # Don't crash the workflow, just log the error
        logger.info("Continuing workflow despite EDA execution failure")
        logger.info("=" * 80)
        
        return updated_state
