import zipfile
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple
from config import settings
from processing.exporter import DatasetExporter
from utils.helpers import setup_logger

logger = setup_logger("ExportManager")

class DatasetExportManager:
    """Orchestrates multi-format exports and packages datasets into compressed zip archives."""

    @staticmethod
    def process_and_package(
        df: pd.DataFrame, 
        dataset_name: str, 
        formats: List[str] = ["csv", "json"]
    ) -> Tuple[Dict[str, str], str]:
        """
        Exports DataFrame to specified formats and creates a zipped bundle.
        
        Args:
            df: Validated Pandas DataFrame
            dataset_name: Base filename (e.g. 'customer_churn')
            formats: List of formats to generate ['csv', 'json', 'jsonl', 'parquet']
            
        Returns:
            Tuple of (dict of format_paths, path_to_zip_archive)
        """
        if df.empty:
            logger.error("Attempted to package an empty DataFrame.")
            return {}, ""

        # Clean dataset name for safe filesystem usage
        safe_name = "".join(c for c in dataset_name if c.isalnum() or c in ("_", "-")).strip()
        if not safe_name:
            safe_name = "synthetic_dataset"

        # Step 1: Export individual file formats
        exported_files = DatasetExporter.export(
            df=df, 
            filename=safe_name, 
            formats=formats
        )

        if not exported_files:
            logger.error("No files were successfully exported.")
            return {}, ""

        # Step 2: Create Zip Archive containing all exported formats
        zip_path = settings.paths.DATASETS_DIR / f"{safe_name}_bundle.zip"
        
        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                for fmt, file_path in exported_files.items():
                    p = Path(file_path)
                    if p.exists() and p.is_file():
                        # Add file to zip using its filename
                        zipf.write(p, arcname=p.name)
            
            logger.info(f"Successfully packaged dataset bundle into zip: {zip_path}")
            return exported_files, str(zip_path)

        except Exception as e:
            logger.error(f"Failed to create zip archive: {e}")
            return exported_files, ""


if __name__ == "__main__":
    test_df = pd.DataFrame([
        {"id": "usr_001", "action": "login", "status": "success"},
        {"id": "usr_002", "action": "checkout", "status": "failed"}
    ])
    
    print("\n--- TESTING PHASE 8 EXPORT MANAGER CHAIN ---")
    file_map, zip_archive = DatasetExportManager.process_and_package(
        df=test_df, 
        dataset_name="user_activity_test", 
        formats=["csv", "json", "parquet"]
    )
    
    print("\n--- EXPORT RESULTS ---")
    for fmt, path in file_map.items():
        print(f"[{fmt.upper()}]: {path}")
    print(f"\n[ZIP BUNDLE ARCHIVE]: {zip_archive}")