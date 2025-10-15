# backend/app/services/vector_db_service.py
import weaviate
import redis
from redis.commands.search.field import VectorField, TextField
from redis.commands.search.query import Query
from redis.commands.search.indexDefinition import IndexDefinition
import numpy as np
from typing import List
from abc import ABC, abstractmethod
from ..config import WEAVIATE_URL, REDIS_HOST, REDIS_PORT, EMBEDDING_DIMENSIONS
import logging
import uuid

logger = logging.getLogger(__name__)

class VectorDB(ABC):
    @abstractmethod
    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        pass

    @abstractmethod
    def search(self, query_vector: List[float]) -> str:
        pass
    
    @abstractmethod
    def close(self):
        pass

class WeaviateService(VectorDB):
    def __init__(self, class_name: str):
        self.client = weaviate.Client(WEAVIATE_URL)
        self.class_name = class_name.capitalize()
        self._create_schema_if_not_exists()

    def _create_schema_if_not_exists(self):
        if not self.client.schema.exists(self.class_name):
            logger.info(f"Creating Weaviate schema for class: {self.class_name}")
            schema = {
                "class": self.class_name,
                "properties": [{"name": "content", "dataType": ["text"]}],
            }
            self.client.schema.create_class(schema)

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        with self.client.batch as batch:
            for text, vector in zip(texts, embeddings):
                batch.add_data_object(
                    data_object={"content": text},
                    class_name=self.class_name,
                    vector=vector
                )
        logger.info(f"Added {len(texts)} documents to Weaviate.")

    def search(self, query_vector: List[float]) -> str:
        result = (
            self.client.query
            .get(self.class_name, ["content"])
            .with_near_vector({"vector": query_vector})
            .with_limit(3)
            .do()
        )
        if "data" in result and "Get" in result["data"] and self.class_name in result["data"]["Get"]:
            return " ".join([item['content'] for item in result['data']['Get'][self.class_name]])
        return "No relevant context found in Weaviate."

    def close(self):
        logger.info("Weaviate v3 client does not require explicit closing.")
        pass

class RedisService(VectorDB):
    def __init__(self, index_name: str, embedding_dim: int):
        self.client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        self.index_name = index_name
        self.embedding_dim = embedding_dim
        self._create_index_if_not_exists()

    def _create_index_if_not_exists(self):
        try:
            self.client.ft(self.index_name).info()
        except redis.exceptions.ResponseError:
            logger.info(f"Creating Redis index '{self.index_name}'")
            schema = (
                TextField("content"),
                VectorField("embedding", "FLAT", {"TYPE": "FLOAT32", "DIM": self.embedding_dim, "DISTANCE_METRIC": "COSINE"})
            )
            definition = IndexDefinition(prefix=["doc:"])
            # This is the correct syntax for redis==4.3.4
            self.client.ft(self.index_name).create_index(fields=schema, definition=definition)

    def add_documents(self, texts: List[str], embeddings: List[List[float]]):
        pipe = self.client.pipeline()
        for text, vector in zip(texts, embeddings):
            key = f"doc:{uuid.uuid4()}"
            embedding_bytes = np.array(vector, dtype=np.float32).tobytes()
            pipe.hset(key, mapping={"content": text, "embedding": embedding_bytes})
        pipe.execute()

    def search(self, query_vector: List[float]) -> str:
        query = (
            Query("*=>[KNN 3 @embedding $query_vec AS score]")
            .sort_by("score")
            .return_fields("content")
            .dialect(2)
        )
        query_params = {"query_vec": np.array(query_vector, dtype=np.float32).tobytes()}
        results = self.client.ft(self.index_name).search(query, query_params).docs
        return " ".join([doc.content for doc in results]) if results else "No relevant context found in Redis."

    def close(self):
        logger.info("Closing Redis client connection.")
        self.client.close()

def get_vector_db(db_name: str, embedding_model_name: str) -> VectorDB:
    class_or_index_name = f"{embedding_model_name.replace('-', '_').replace('/', '_').replace('.', '_')}{db_name}"
    if db_name == "Weaviate":
        return WeaviateService(class_name=class_or_index_name)
    elif db_name == "Redis":
        embedding_dim = EMBEDDING_DIMENSIONS[embedding_model_name]
        return RedisService(index_name=class_or_index_name, embedding_dim=embedding_dim)
    else:
        raise ValueError(f"Unknown vector database: {db_name}")