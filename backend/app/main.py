# backend/app/main.py
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from .models import SetupRequest, ChatRequest, IngestRequest
from .services import embedding_service, vector_db_service, llm_service, mcp_service

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# This dictionary will hold our initialized services
PIPELINE_STATE = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # This code runs on startup
    yield
    # This code runs on shutdown, ensuring connections are closed
    logger.info("Application shutting down...")
    if "vector_db" in PIPELINE_STATE and PIPELINE_STATE["vector_db"]:
        PIPELINE_STATE["vector_db"].close()
    logger.info("Cleanup finished.")

app = FastAPI(title="AI Playground API", lifespan=lifespan)

@app.post("/setup")
async def setup_pipeline(request: SetupRequest):
    """Sets up the selected AI pipeline."""
    logger.info(f"Setting up pipeline with: {request.model_dump()}")
    try:
        # Before creating a new DB connection, close the old one if it exists
        if "vector_db" in PIPELINE_STATE and PIPELINE_STATE["vector_db"]:
            logger.info("Closing existing vector database connection.")
            PIPELINE_STATE["vector_db"].close()

        # 1. Load Embedding Model
        PIPELINE_STATE["embedding_model_name"] = request.embedding_model
        PIPELINE_STATE["embedding_model"] = embedding_service.get_embedding_model(request.embedding_model)
        logger.info("✅ Embedding Model loaded.")

        # 2. Initialize Vector DB
        PIPELINE_STATE["vector_db_name"] = request.vector_db
        PIPELINE_STATE["vector_db"] = vector_db_service.get_vector_db(
            db_name=request.vector_db,
            embedding_model_name=request.embedding_model
        )
        logger.info("✅ Vector DB initialized.")

        # 3. Load LLM
        PIPELINE_STATE["llm_name"] = request.llm
        PIPELINE_STATE["llm"] = llm_service.get_llm_pipeline(request.llm)
        logger.info("✅ LLM loaded.")

        return {"message": "Pipeline setup successful!"}
    except Exception as e:
        logger.error(f"Error during setup: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: ChatRequest):
    """Handles a chat query using the configured pipeline."""
    if "llm" not in PIPELINE_STATE:
        raise HTTPException(status_code=400, detail="Pipeline not set up. Please call /setup first.")

    try:
        logger.info(f"Received query: '{request.query}'")
        query_vector = PIPELINE_STATE["embedding_model"].encode(request.query).tolist()
        retrieved_context = PIPELINE_STATE["vector_db"].search(query_vector)
        logger.info(f"Retrieved context: {retrieved_context}")
        response = PIPELINE_STATE["llm"](query=request.query, context=retrieved_context)
        logger.info(f"Generated response: {response}")
        return {"response": response}

    except Exception as e:
        logger.error(f"Error during chat: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
async def ingest_data(request: IngestRequest):
    """(Bonus) Ingests data from an external source via MCP Server."""
    if "vector_db" not in PIPELINE_STATE:
        raise HTTPException(status_code=400, detail="Pipeline not set up. Please call /setup first.")

    try:
        logger.info(f"Ingesting data from '{request.source}' with query '{request.query}'")
        data = mcp_service.fetch_data(source=request.source, query=request.query)
        
        if not data:
            message = f"No data found for topic '{request.query}' from {request.source}."
            logger.warning(message)
            return {"message": message}

        embeddings = PIPELINE_STATE["embedding_model"].encode(data).tolist()
        PIPELINE_STATE["vector_db"].add_documents(data, embeddings)
        logger.info(f"Successfully ingested {len(data)} documents.")
        return {"message": f"Successfully ingested {len(data)} documents from {request.source}."}
        
    except Exception as e:
        logger.error(f"Error during ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))