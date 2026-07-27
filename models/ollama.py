import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from config import settings
from utils.helpers import setup_logger

logger = setup_logger("ModelFactory")

def get_llm_model(model_type: str = "fast", temperature: float = 0.7, json_mode: bool = False, provider: str = None):
    """
    Factory function defaulting to Gemini Cloud AI, falling back to local Ollama if unconfigured.
    """
    selected_provider = (provider or settings.models.DEFAULT_PROVIDER or "gemini").lower()
    api_key = settings.keys.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY")

    if selected_provider == "gemini" and api_key:
        logger.info(f"Initializing Default Provider: Gemini Cloud AI (gemini-2.5-flash, temp={temperature})")
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature
        )

    # Fallback to local Ollama
    model_name = settings.models.FAST_MODEL if model_type == "fast" else settings.models.QUALITY_MODEL
    format_type = "json" if json_mode else None

    logger.info(f"Fallback Provider: Ollama Local Model ({model_name})")
    return ChatOllama(
        base_url=settings.models.OLLAMA_BASE_URL,
        model=model_name,
        temperature=temperature,
        format=format_type
    )