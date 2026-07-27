import json
import re
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from utils.helpers import setup_logger, clean_json_string

logger = setup_logger("DatasetParser")

class GenericDatasetSchema(BaseModel):
    """Fallback validation schema ensuring every generation contains a samples array."""
    samples: List[Dict[str, Any]] = Field(default_factory=list)

class RobustDatasetParser:
    """Production-grade parser with regex fallback for LLM-generated JSON."""

    @staticmethod
    def parse_samples(llm_output: str) -> List[Dict[str, Any]]:
        """
        Parses and validates raw LLM output into a clean list of dictionary records.
        """
        if not llm_output or not llm_output.strip():
            logger.error("LLM output is empty.")
            return []

        cleaned_text = clean_json_string(llm_output)

        # Attempt 1: Direct JSON parse
        try:
            data = json.loads(cleaned_text)
            return RobustDatasetParser._extract_samples(data)
        except json.JSONDecodeError:
            logger.warning("Direct JSON parsing failed. Attempting regex extraction.")

        # Attempt 2: Extract JSON object using regex block matching
        match = re.search(r"\{.*\}", llm_output, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return RobustDatasetParser._extract_samples(data)
            except json.JSONDecodeError as e:
                logger.error(f"Regex JSON extraction failed: {e}")

        # Attempt 3: Extract array directly
        array_match = re.search(r"\[.*\]", llm_output, re.DOTALL)
        if array_match:
            try:
                samples = json.loads(array_match.group(0))
                if isinstance(samples, list):
                    return samples
            except json.JSONDecodeError as e:
                logger.error(f"Array JSON extraction failed: {e}")

        logger.error("All JSON parsing strategies failed to parse output.")
        return []

    @staticmethod
    def _extract_samples(parsed_json: Any) -> List[Dict[str, Any]]:
        """Extracts the underlying sample array from parsed dictionary."""
        if isinstance(parsed_json, dict):
            if "samples" in parsed_json and isinstance(parsed_json["samples"], list):
                return parsed_json["samples"]
            elif "data" in parsed_json and isinstance(parsed_json["data"], list):
                return parsed_json["data"]
            # If a single dictionary sample was returned
            elif len(parsed_json) > 0 and not any(isinstance(v, list) for v in parsed_json.values()):
                return [parsed_json]
        elif isinstance(parsed_json, list):
            return parsed_json
            
        return []