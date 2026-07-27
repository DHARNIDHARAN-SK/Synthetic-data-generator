import pandas as pd
from typing import List, Dict, Any
from chains.dataset_generator import DatasetGeneratorChain
from utils.helpers import setup_logger

logger = setup_logger("BalancingEngine")

class DatasetBalancingEngine:
    """Detects class imbalances and backfills missing minority target labels."""

    @staticmethod
    def balance_dataset(
        samples: List[Dict[str, Any]], 
        target_column: str, 
        dataset_type: str, 
        original_prompt: str
    ) -> List[Dict[str, Any]]:
        """
        Detects class imbalance in target_column and backfills minority classes.
        """
        if not samples or not target_column:
            return samples

        df = pd.DataFrame(samples)
        if target_column not in df.columns:
            logger.warning(f"Target column '{target_column}' not found in dataset. Skipping balancing.")
            return samples

        value_counts = df[target_column].value_counts()
        max_class_count = value_counts.max()
        logger.info(f"Class distribution for '{target_column}':\n{value_counts.to_dict()}")

        balanced_samples = list(samples)
        generator = DatasetGeneratorChain(dataset_type=dataset_type)

        for label_value, count in value_counts.items():
            shortfall = max_class_count - count
            if shortfall > 0:
                logger.info(f"Class '{label_value}' is imbalanced. Generating {shortfall} backfill samples.")
                
                targeted_prompt = (
                    f"{original_prompt} "
                    f"CRITICAL CONSTRAINT: Explicitly generate records where the column '{target_column}' MUST be equal to '{label_value}'."
                )
                
                backfill_samples = generator.generate(
                    enhanced_prompt=targeted_prompt, 
                    num_samples=shortfall
                )
                balanced_samples.extend(backfill_samples)

        logger.info(f"Dataset balancing finished. Total rows after backfill: {len(balanced_samples)}")
        return balanced_samples