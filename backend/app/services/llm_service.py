# backend/app/services/llm_service.py
from ..config import LLM_MODELS
import logging

logger = logging.getLogger(__name__)

# IMPORTANT NOTE: This is a lightweight MOCK that simulates an LLM's behavior.
# For a real implementation, you would replace this class with a call to a
# real model from Hugging Face, llama.cpp, etc.

class MockLLM:
    """A mock class to simulate LLM responses for development."""
    def __init__(self, model_name: str):
        self.model_name = model_name
        logger.warning(f"INITIALIZING MOCK LLM for '{self.model_name}'. This is NOT a real LLM.")

    def __call__(self, query: str, context: str) -> str:
        """
        This is the updated logic.
        Instead of returning a fixed string, it now returns the context it was given.
        """
        prompt = f"""
        Using the following context, answer the user's query.
        Context: {context}
        Query: {query}
        Answer:
        """
        logger.info(f"--- MOCK LLM PROMPT ---\n{prompt}")

        # If context was found, return it. Otherwise, return a default message.
        if context and "No relevant context found" not in context:
            # We add a small header to make it clear this is processed info.
            return f"From {self.model_name} (using retrieved context):\n\n{context}"
        else:
            return f"I could not find any information about '{query}' in the database."

def get_llm_pipeline(model_name: str):
    """
    Returns a mock LLM pipeline.
    """
    if model_name not in LLM_MODELS:
        raise ValueError(f"Unknown LLM: {model_name}")

    # Using the MockLLM for demonstration purposes.
    return MockLLM(model_name)