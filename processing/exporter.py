import pandas as pd
from pathlib import Path
from typing import Dict, List
from datasets import Dataset
from config import settings
from utils.helpers import setup_logger

logger = setup_logger("DatasetExporter")

class DatasetExporter:
    """Handles multi-format export operations."""

    @staticmethod
    def export(df: pd.DataFrame, filename: str, formats: List[str]) -> Dict[str, str]:
        """
        Exports a Pandas DataFrame into specified file formats.
        
        Args:
            df: Validated Pandas DataFrame
            filename: Name of output file (without extension)
            formats: List of target formats ['csv', 'json', 'jsonl', 'parquet', 'hf']
            
        Returns:
            Dict mapping format name to absolute file path output.
        """
        if df.empty:
            logger.error("Cannot export an empty DataFrame.")
            return {}

        results = {}
        base_dir = settings.paths.DATASETS_DIR
        
        for fmt in formats:
            fmt_lower = fmt.lower()
            path = base_dir / f"{filename}.{fmt_lower}"
            try:
                if fmt_lower == "csv":
                    df.to_csv(path, index=False)
                    results["csv"] = str(path)
                elif fmt_lower == "json":
                    df.to_json(path, orient="records", indent=2)
                    results["json"] = str(path)
                elif fmt_lower == "jsonl":
                    df.to_json(path, orient="records", lines=True)
                    results["jsonl"] = str(path)
                elif fmt_lower == "parquet":
                    df.to_parquet(path, index=False)
                    results["parquet"] = str(path)
                elif fmt_lower == "hf":
                    hf_path = base_dir / f"{filename}_hf"
                    hf_ds = Dataset.from_pandas(df)
                    hf_ds.save_to_disk(str(hf_path))
                    results["hf"] = str(hf_path)
                    logger.info(f"Exported HF Dataset to {hf_path}")
                    continue
                
                logger.info(f"Exported {fmt_lower.upper()} to {path}")
            except Exception as e:
                logger.error(f"Failed to export {fmt_lower}: {e}")
                
        return results


if __name__ == "__main__":
    # Internal test block (only runs when executing this file directly)
    from processing.validator import DataValidator

    test_samples = [
        {"age": 38, "tenure": 76, "monthly_charges": 120.5, "churned": "No"},
        {"age": 45, "tenure": 59, "monthly_charges": 85.3, "churned": "Yes"}
    ]
    
    print("\n--- RUNNING PHASE 5 EXPORTER TEST ---")
    df_validated = DataValidator.clean_and_structure(test_samples)
    
    exported_files = DatasetExporter.export(
        df=df_validated, 
        filename="churn_test_export", 
        formats=["csv", "json", "jsonl", "parquet"]
    )
    
    print("\n--- EXPORTED FILE PATHS ---")
    for fmt, path in exported_files.items():
        print(f"[{fmt.upper()}]: {path}")