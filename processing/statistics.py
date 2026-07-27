import pandas as pd
import plotly.express as px
from typing import Dict, Any, Optional
from utils.helpers import setup_logger

logger = setup_logger("DatasetStatistics")

class DatasetStatistics:
    """Calculates statistical summary metrics and generates interactive Plotly visualizations."""

    @staticmethod
    def compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates core statistical summary metrics for a dataset."""
        if df.empty:
            return {
                "total_rows": 0,
                "total_columns": 0,
                "missing_values": 0,
                "duplicate_percentage": 0.0,
                "columns": []
            }

        total_rows = len(df)
        total_cols = len(df.columns)
        missing_count = int(df.isnull().sum().sum())
        
        # Calculate row-level exact duplicates
        duplicate_rows = df.duplicated().sum()
        dup_percentage = round((duplicate_rows / total_rows) * 100, 2) if total_rows > 0 else 0.0

        # String feature average length calculation
        text_cols = df.select_dtypes(include=["object", "string"]).columns
        avg_text_length = 0.0
        if len(text_cols) > 0:
            avg_text_length = round(float(df[text_cols].astype(str).map(len).mean().mean()), 2)

        metrics = {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "missing_values": missing_count,
            "duplicate_percentage": dup_percentage,
            "average_text_length": avg_text_length,
            "columns": list(df.columns)
        }
        
        logger.info(f"Computed metrics for {total_rows} rows x {total_cols} columns.")
        return metrics

    @staticmethod
    def generate_distribution_plot(df: pd.DataFrame, target_column: Optional[str] = None):
        """Generates a Plotly distribution figure for a target column or default categorical feature."""
        if df.empty:
            return None

        # Determine best column to plot
        col_to_plot = target_column
        if not col_to_plot or col_to_plot not in df.columns:
            # Pick first categorical/string column, or first column overall
            cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns
            col_to_plot = cat_cols[0] if len(cat_cols) > 0 else df.columns[0]

        value_counts = df[col_to_plot].astype(str).value_counts().reset_index()
        value_counts.columns = [col_to_plot, "Count"]

        fig = px.bar(
            value_counts,
            x=col_to_plot,
            y="Count",
            title=f"Feature Distribution: '{col_to_plot}'",
            labels={col_to_plot: col_to_plot, "Count": "Frequency"},
            template="plotly_white"
        )
        return fig