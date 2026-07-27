import pandas as pd
from typing import List, Dict, Any
from datasets import Dataset
from utils.helpers import setup_logger

logger = setup_logger("DataValidator")

class DataValidator:
    """Validates, cleans, and standardizes synthetic raw records."""

    @staticmethod
    def clean_and_structure(samples: List[Dict[str, Any]]) -> pd.DataFrame:
        """Converts raw dict samples into a uniform DataFrame, filling missing keys."""
        if not samples:
            logger.warning("Empty sample list passed.")
            return pd.DataFrame()

        # Pandas automatically handles keys as columns; 
        # missing keys in some rows will result in NaN, which we fill.
        df = pd.DataFrame(samples)
        df.dropna(how="all", inplace=True)
        df.fillna(value="N/A", inplace=True)

        logger.info(f"Validated DataFrame: {df.shape[0]} rows, {df.shape[1]} columns.")
        return df

    @staticmethod
    def to_hf_dataset(df: pd.DataFrame) -> Dataset:
        """Converts Pandas DataFrame to a Hugging Face Dataset."""
        if df.empty:
            return Dataset.from_dict({})
        return Dataset.from_pandas(df)