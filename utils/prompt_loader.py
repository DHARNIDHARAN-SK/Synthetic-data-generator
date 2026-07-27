from config import settings
from utils.helpers import setup_logger

logger = setup_logger("PromptLoader")

def load_prompt_template(dataset_type: str) -> str:
    """Loads text prompt template file for a specific domain."""
    file_path = settings.paths.PROMPTS_DIR / f"{dataset_type.lower()}.txt"
    
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
            
    logger.warning(f"Prompt template file {file_path} not found. Using generic fallback template.")
    return f"Generate a high-quality synthetic {{dataset_type}} dataset based on requirements: {{enhanced_prompt}}. Output exactly {{num_samples}} JSON samples."