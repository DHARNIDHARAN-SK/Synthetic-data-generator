from typing import List, Dict, Any
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from models.ollama import get_llm_model
from utils.prompt_loader import load_prompt_template
from processing.parser import RobustDatasetParser
from utils.helpers import setup_logger

logger = setup_logger("DatasetGenerator")

# Domain types requiring higher-capacity reasoning models
REASONING_DATASET_TYPES = {"code", "sql", "reasoning"}

class DatasetGeneratorChain:

   
    """Orchestrates structured synthetic data generation across domain types."""

    def __init__(self, dataset_type: str = "classification"):
        self.dataset_type = dataset_type.lower()
        
        # Route heavy code/reasoning datasets to reasoning model, others to balanced model
        model_mode = "reasoning" if self.dataset_type in REASONING_DATASET_TYPES else "balanced"
        self.llm = get_llm_model(model_type=model_mode, temperature=0.7, json_mode=True)
        
        template_text = load_prompt_template(self.dataset_type)
        self.prompt = PromptTemplate(
            template=template_text,
            input_variables=["prompt", "num_samples"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def generate(self, enhanced_prompt: str, num_samples: int = 5) -> List[Dict[str, Any]]:
        """
        Executes generation sequence and returns parsed structured records.
        """
        logger.info(f"Generating {num_samples} samples for type '{self.dataset_type}'")
        try:
            raw_response = self.chain.invoke({
                "prompt": enhanced_prompt,
                "num_samples": num_samples
            })
            
            samples = RobustDatasetParser.parse_samples(raw_response)
            logger.info(f"Successfully generated and parsed {len(samples)} records.")
            return samples
        except Exception as e:
            logger.error(f"Dataset generation failed for type '{self.dataset_type}': {e}")
            return []
if __name__ == "__main__":
    # Quick sanity test run
    generator = DatasetGeneratorChain(dataset_type="classification")
    test_samples = generator.generate(
        enhanced_prompt="Generate customer churn dataset with age, tenure, monthly_charges, and churned (Yes/No).",
        num_samples=2
    )
    print("\n--- TEST GENERATION OUTPUT ---")
    print(test_samples)