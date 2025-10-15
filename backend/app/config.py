# backend/app/config.py

# --- Embedding Models ---
# Recommended: BAAI/bge-base-en-v1.5 (balanced) [cite: 9]
# Recommended: sentence-transformers/all-MiniLM-L6-v2 (lightweight) [cite: 10]
EMBEDDING_MODELS = {
    "BGE": "BAAI/bge-base-en-v1.5",
    "all-MiniLM": "sentence-transformers/all-MiniLM-L6-v2"
}

EMBEDDING_DIMENSIONS = {
    "BGE": 768,
    "all-MiniLM": 384
}

# --- Vector Databases ---
VECTOR_DBS = ["Weaviate", "Redis"]

# --- Large Language Models (LLMs) ---
# Recommended: Llama 3 (8B) [cite: 21]
# Recommended: GPT-J (6B) [cite: 22]
LLM_MODELS = {
    "Llama 3 (8B)": "meta-llama/Llama-2-7b-chat-hf", # Using Llama 2 as a placeholder for accessibility
    "GPT-J (6B)": "EleutherAI/gpt-j-6B"
}

# --- Database Connection ---
WEAVIATE_URL = "http://localhost:8080"
REDIS_HOST = "localhost"
REDIS_PORT = 6379