from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from models.ollama import get_llm_model
from utils.helpers import setup_logger

logger = setup_logger("PromptEnhancerChain")

ENHANCER_PROMPT = """
You are an expert Prompt Engineer specializing in synthetic dataset generation for AI/ML models.
Transform the following short/raw user dataset prompt into a detailed, technical specification prompt.

Raw User Request: "{raw_prompt}"
Dataset Domain/Type: "{dataset_type}"

Write an enhanced, highly detailed system prompt that specifies:
1. Target attributes, schema columns, and exact data types.
2. Value distributions, realistic noise, and boundary constraints.
3. Edge cases and specific domain rules to adhere to.

Provide ONLY the enhanced prompt string.
"""

class PromptEnhancerChain:
    """Enhances raw user prompts into rich LLM generation specifications."""

    def __init__(self, provider: str = None):
        try:
            self.llm = get_llm_model(model_type="fast", temperature=0.7, json_mode=False, provider=provider)
            self.prompt = PromptTemplate(template=ENHANCER_PROMPT, input_variables=["raw_prompt", "dataset_type"])
            self.chain = self.prompt | self.llm | StrOutputParser()
        except Exception as e:
            logger.error(f"Failed to initialize PromptEnhancerChain LLM: {e}")
            self.chain = None

    def enhance(self, raw_user_prompt: str, dataset_type: str = "classification") -> str:
        """Executes prompt enhancement chain with fallback handling."""
        if not raw_user_prompt or not str(raw_user_prompt).strip():
            return "Please enter a valid raw prompt string to enhance."

        if not self.chain:
            return f"Enhanced Prompt (Offline Fallback):\nGenerate a highly detailed synthetic dataset for {dataset_type} matching: {raw_user_prompt}"

        try:
            enhanced_text = self.chain.invoke({
                "raw_prompt": str(raw_user_prompt).strip(),
                "dataset_type": dataset_type
            })
            return str(enhanced_text).strip()
        except Exception as e:
            logger.error(f"Error during prompt enhancement execution: {e}")
            return f"Enhanced Specification:\nCreate a production-ready synthetic dataset for task domain '{dataset_type}' with schema matching: {raw_user_prompt}."