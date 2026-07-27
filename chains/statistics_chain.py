import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from models.ollama import get_llm_model
from processing.statistics import DatasetStatistics
from utils.helpers import setup_logger

logger = setup_logger("StatisticsChain")

REPORT_PROMPT = """
You are a Lead Data Scientist.
Analyze the following statistical metadata of a synthetic dataset and write a brief, professional summary report.

Dataset Metadata:
- Total Samples: {total_rows}
- Features/Columns: {total_columns} ({columns})
- Missing Values: {missing_values}
- Duplicate Percentage: {duplicate_percentage}%
- Avg Text String Length: {average_text_length} chars

Write a concise 3-bullet point executive summary covering:
1. Overall Data Completeness & Quality
2. Structural Diversity
3. Recommended ML/AI Downstream Task Application

Provide ONLY the 3 bullet points.
"""

class DatasetReportChain:
    """LangChain pipeline for generating AI summary reports for dataset metrics."""

    def __init__(self):
        self.llm = get_llm_model(model_type="fast", temperature=0.3, json_mode=False)
        self.prompt = PromptTemplate(
            template=REPORT_PROMPT,
            input_variables=["total_rows", "total_columns", "columns", "missing_values", "duplicate_percentage", "average_text_length"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate_report(self, df: pd.DataFrame) -> str:
        """Executes metrics calculation and returns LLM-generated summary report."""
        if df.empty:
            return "Cannot generate report for empty dataset."

        metrics = DatasetStatistics.compute_metrics(df)
        try:
            report = self.chain.invoke({
                "total_rows": metrics["total_rows"],
                "total_columns": metrics["total_columns"],
                "columns": ", ".join(metrics["columns"]),
                "missing_values": metrics["missing_values"],
                "duplicate_percentage": metrics["duplicate_percentage"],
                "average_text_length": metrics["average_text_length"]
            })
            return report.strip()
        except Exception as e:
            logger.error(f"Failed to generate summary report: {e}")
            return "Dataset summary report generation failed."


if __name__ == "__main__":
    test_df = pd.DataFrame([
        {"age": 38, "tenure": 76, "monthly_charges": 120.5, "churned": "No"},
        {"age": 45, "tenure": 59, "monthly_charges": 85.3, "churned": "Yes"},
        {"age": 29, "tenure": 12, "monthly_charges": 45.0, "churned": "No"}
    ])
    
    print("\n--- TESTING PHASE 7 ANALYTICS & REPORT CHAIN ---")
    report_chain = DatasetReportChain()
    summary = report_chain.generate_report(test_df)
    
    print("\n--- EXECUTIVE DATASET REPORT ---")
    print(summary)