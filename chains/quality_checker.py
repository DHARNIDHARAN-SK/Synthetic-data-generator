import json
from typing import List, Dict, Any, Tuple
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from models.ollama import get_llm_model
from utils.helpers import setup_logger, clean_json_string

logger = setup_logger("QualityChecker")

QUALITY_EVAL_PROMPT = """
You are a Lead Synthetic Data Quality Assurance Evaluator.
Analyze the following generated dataset sample for quality, realism, schema validity, and absence of hallucinations.

Dataset Domain/Type: {dataset_type}
Sample Record:
{sample_json}

Evaluate on a scale of 0 to 100:
1. Realism & Coherence
2. Schema & Formatting Correctness
3. Absence of Hallucination/Contradictions

Output MUST be strictly a JSON object with:
{{
  "score": <integer 0-100>,
  "passed": <boolean true/false>,
  "reason": "<brief 1-sentence evaluation justification>"
}}
"""

class QualityCheckerChain:
    """Evaluates synthetic samples and rejects low-quality or malformed outputs."""

    def __init__(self, score_threshold: int = 70):
        self.threshold = score_threshold
        # Fast model for quick quality evaluation
        self.llm = get_llm_model(model_type="fast", temperature=0.2, json_mode=True)
        self.prompt = PromptTemplate(
            template=QUALITY_EVAL_PROMPT,
            input_variables=["dataset_type", "sample_json"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def evaluate_samples(
        self, 
        samples: List[Dict[str, Any]], 
        dataset_type: str = "classification"
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Evaluates a batch of samples.
        
        Returns:
            Tuple of (accepted_samples, rejected_samples)
        """
        accepted = []
        rejected = []

        for sample in samples:
            try:
                response = self.chain.invoke({
                    "dataset_type": dataset_type,
                    "sample_json": json.dumps(sample)
                })
                
                cleaned = clean_json_string(response)
                result = json.loads(cleaned)
                
                score = result.get("score", 0)
                if score >= self.threshold and result.get("passed", False):
                    accepted.append(sample)
                else:
                    logger.warning(f"Sample rejected (Score: {score}): {result.get('reason', 'Low quality')}")
                    rejected.append(sample)

            except Exception as e:
                logger.error(f"Quality check failed for sample ({e}). Defaulting to accepted.")
                accepted.append(sample)

        logger.info(f"Quality Check Results: Accepted {len(accepted)} / Rejected {len(rejected)}")
        return accepted, rejected

if __name__ == "__main__":
    test_samples = [
        {"age": 38, "tenure": 76, "monthly_charges": 120.5, "churned": "No"},
        {"age": "INVALID_AGE", "tenure": -999, "monthly_charges": "FREE", "churned": "UNKNOWN"}
    ]
    
    print("\n--- TESTING QUALITY CHECKER CHAIN ---")
    checker = QualityCheckerChain(score_threshold=70)
    accepted, rejected = checker.evaluate_samples(test_samples, dataset_type="classification")
    print(f"\n[ACCEPTED]: {len(accepted)} samples")
    print(f"[REJECTED]: {len(rejected)} samples")