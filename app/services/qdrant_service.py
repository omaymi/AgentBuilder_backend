from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue,
    PointStruct, VectorParams, Distance
)
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
from app.core.config import settings
import logging
import uuid

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry
# Each key maps to (HuggingFace model name, vector dimension)
# ---------------------------------------------------------------------------
EMBEDDING_MODELS: Dict[str, Dict[str, Any]] = {
    "e5": {
        "model_name": "intfloat/multilingual-e5-large",
        "dimension": 1024,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
    "bge": {
        "model_name": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        # BGE models need a query prefix for retrieval tasks
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
    },
    "mpnet": {
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "dimension": 768,
        "query_prefix": "",
        "passage_prefix": "",
    },
}

# Default fallback (used for Vector Search node at inference time if no model stored in collection)
DEFAULT_MODEL_KEY = "e5"


class QdrantService:
    """Service for interacting with Qdrant with multi-model embedding support."""

    def __init__(self):
        try:
            self.client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                timeout=60,
            )
            # Lazy-loaded model cache: { model_key -> SentenceTransformer }
            self._models: Dict[str, SentenceTransformer] = {}
            logger.info(f"Qdrant connection established: {settings.QDRANT_URL}")
        except Exception as e:
            logger.error(f"Qdrant init error: {e}")
            raise

    # ------------------------------------------------------------------
    # Model loading helpers
    # ------------------------------------------------------------------

    def _get_model(self, model_key: str) -> SentenceTransformer:
        """Return (loading if needed) the SentenceTransformer for the given key."""
        if model_key not in EMBEDDING_MODELS:
            logger.warning(f"Unknown model key '{model_key}', falling back to '{DEFAULT_MODEL_KEY}'.")
            model_key = DEFAULT_MODEL_KEY

        if model_key not in self._models:
            model_name = EMBEDDING_MODELS[model_key]["model_name"]
            logger.info(f"Loading embedding model '{model_key}' ({model_name}) …")
            self._models[model_key] = SentenceTransformer(model_name)
            logger.info(f"Model '{model_key}' loaded successfully.")

        return self._models[model_key]

    def get_embedding(self, text: str, model_key: str = DEFAULT_MODEL_KEY) -> List[float]:
        """Generate an embedding vector for a text using the specified model."""
        model = self._get_model(model_key)
        cfg = EMBEDDING_MODELS.get(model_key, EMBEDDING_MODELS[DEFAULT_MODEL_KEY])
        prefixed = cfg["query_prefix"] + text
        embedding = model.encode(prefixed, normalize_embeddings=True)
        return embedding.tolist()

    def get_passage_embedding(self, text: str, model_key: str = DEFAULT_MODEL_KEY) -> List[float]:
        """Generate an embedding for a passage (document chunk) using the correct prefix."""
        model = self._get_model(model_key)
        cfg = EMBEDDING_MODELS.get(model_key, EMBEDDING_MODELS[DEFAULT_MODEL_KEY])
        prefixed = cfg["passage_prefix"] + text
        embedding = model.encode(prefixed, normalize_embeddings=True)
        return embedding.tolist()

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def list_collections(self) -> List[str]:
        """List all available Qdrant collections."""
        try:
            collections = self.client.get_collections()
            return [col.name for col in collections.collections]
        except Exception as e:
            logger.error(f"Error listing collections: {e}")
            raise

    def test_connection(self) -> bool:
        try:
            self.list_collections()
            return True
        except Exception:
            return False

    def create_collection_if_not_exists(self, collection_name: str, vector_size: int):
        """Create a Qdrant collection if it does not already exist."""
        try:
            collections = self.list_collections()
            if collection_name not in collections:
                logger.info(f"Creating Qdrant collection '{collection_name}' (dim={vector_size})")
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
        except Exception as e:
            logger.error(f"Error creating collection '{collection_name}': {e}")
            raise

    def delete_collection(self, collection_name: str):
        """Delete a Qdrant collection."""
        try:
            logger.info(f"Deleting Qdrant collection: {collection_name}")
            self.client.delete_collection(collection_name=collection_name)
            return True
        except Exception as e:
            logger.error(f"Error deleting collection '{collection_name}': {e}")
            raise

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def upsert_documents(
        self,
        collection_name: str,
        documents: list,
        model_key: str = DEFAULT_MODEL_KEY,
    ):
        """
        Vectorise and upsert document chunks into Qdrant.

        For Parent-Child chunks the child's page_content is embedded
        (small & precise), while the parent_text stored in metadata will
        be returned at retrieval time so the LLM gets rich context.
        """
        try:
            points = []
            for doc in documents:
                # Embed the child text (small, precise)
                vector = self.get_passage_embedding(doc.page_content, model_key)

                payload = {
                    "text": doc.page_content,
                    "model_key": model_key,
                    **doc.metadata,
                }

                points.append(
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload=payload,
                    )
                )

            # Batch upsert
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(collection_name=collection_name, points=batch)

            logger.info(f"{len(points)} chunks upserted into '{collection_name}' using model '{model_key}'.")

        except Exception as e:
            logger.error(f"Error upserting into '{collection_name}': {e}")
            raise

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        collection_name: str = None,
        top_k: int = 5,
        score_threshold: float = 0.3,
        filters: Optional[Dict[str, Any]] = None,
        model_key: str = DEFAULT_MODEL_KEY,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search in Qdrant using Parent-Child retrieval:

        - The query is embedded with the child-sized model.
        - The search matches against child vectors.
        - If a child has a `parent_text` in its payload, that richer
          text is returned as `content` instead of the child snippet.
        """
        if collection_name is None:
            collection_name = settings.DEFAULT_COLLECTION

        try:
            # Auto-detect correct model key based on collection config
            col_info = self.client.get_collection(collection_name)
            vector_config = col_info.config.params.vectors
            
            if isinstance(vector_config, dict):
                # Named vectors (like "dense")
                dim = list(vector_config.values())[0].size
            else:
                # Anonymous vector
                dim = vector_config.size
                
            # Find matching model key
            for mk, config in EMBEDDING_MODELS.items():
                if config["dimension"] == dim:
                    model_key = mk
                    break
        except Exception as e:
            logger.warning(f"Could not auto-detect model from collection '{collection_name}': {e}")

        try:
            query_vector = self.get_embedding(query, model_key)

            qdrant_filter = None
            if filters:
                qdrant_filter = self._build_filter(filters)

            logger.info(f"Searching '{collection_name}' | model={model_key} | query={query[:60]}…")

            try:
                search_result = self.client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    limit=top_k,
                    score_threshold=score_threshold,
                    query_filter=qdrant_filter,
                )
            except Exception as e:
                if "Not existing vector name error" in str(e):
                    logger.info("Retrying query with using='dense' (named vector).")
                    search_result = self.client.query_points(
                        collection_name=collection_name,
                        query=query_vector,
                        using="dense",
                        limit=top_k,
                        score_threshold=score_threshold,
                        query_filter=qdrant_filter,
                    )
                else:
                    raise e
            
            points = search_result.points

            results = []
            seen_parents = set()

            for hit in points:
                payload = hit.payload or {}
                parent_text = payload.get("parent_text")
                child_text = payload.get("text", payload.get("content", ""))
                parent_idx = payload.get("parent_idx")

                # De-duplicate: if we already returned this parent, skip
                if parent_text and parent_idx is not None:
                    key = (collection_name, parent_idx)
                    if key in seen_parents:
                        continue
                    seen_parents.add(key)

                results.append({
                    "id": hit.id,
                    "score": hit.score,
                    # Return parent context when available (Parent-Child strategy)
                    "content": parent_text if parent_text else child_text,
                    "child_content": child_text,
                    "metadata": payload,
                })

            logger.info(f"Found {len(results)} results (after parent de-dup).")
            return results

        except Exception as e:
            logger.error(f"Error searching Qdrant: {e}")
            raise

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in filters.items()
        ]
        return Filter(must=conditions) if conditions else None


# Global singleton
qdrant_service = QdrantService()
