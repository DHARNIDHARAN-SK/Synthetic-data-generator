import os
from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent

class PathConfig(BaseModel):
    BASE_DIR: Path = BASE_DIR
    DATASETS_DIR: Path = BASE_DIR / "datasets"
    OUTPUTS_DIR: Path = BASE_DIR / "outputs"
    PROMPTS_DIR: Path = BASE_DIR / "prompts"

class ModelConfig(BaseModel):
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    FAST_MODEL: str = os.getenv("FAST_MODEL", "llama3.2:3b")
    QUALITY_MODEL: str = os.getenv("QUALITY_MODEL", "llama3.2:3b")
    DEFAULT_PROVIDER: str = os.getenv("DEFAULT_PROVIDER", "gemini")

class APIKeyConfig(BaseModel):
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

class Settings(BaseModel):
    paths: PathConfig = PathConfig()
    models: ModelConfig = ModelConfig()
    keys: APIKeyConfig = APIKeyConfig()

settings = Settings()

# Ensure required directories exist
settings.paths.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
settings.paths.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
settings.paths.PROMPTS_DIR.mkdir(parents=True, exist_ok=True)