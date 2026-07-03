from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from typing import List, Optional
from app.services.document_service import document_service
from app.services.qdrant_service import qdrant_service, EMBEDDING_MODELS
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/vectors", tags=["Vectors"])


@router.post("/upload")
async def upload_documents(
    collection_name: str = Form(...),
    chunking_strategy: str = Form(...),
    embedding_method: Optional[str] = Form(None),
    files: List[UploadFile] = File(...),
):
    """
    Upload documents, chunk them using Parent-Child strategy, and index in Qdrant.
    The `embedding_method` field accepts: 'bge' or 'mpnet'.
    """
    try:
        model_key = embedding_method or "bge"
        if model_key not in EMBEDDING_MODELS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Modèle d'embedding inconnu: '{model_key}'. Valeurs acceptées: {list(EMBEDDING_MODELS.keys())}",
            )

        logger.info(
            f"Upload: {len(files)} fichier(s) → collection='{collection_name}' "
            f"strategy='{chunking_strategy}' model='{model_key}'"
        )

        num_chunks = await document_service.process_and_index_files(
            files=files,
            collection_name=collection_name,
            chunking_strategy=chunking_strategy,
            embedding_method=model_key,
        )

        return {
            "message": f"{len(files)} fichier(s) indexé(s) avec succès.",
            "chunks_created": num_chunks,
            "collection": collection_name,
            "embedding_model": EMBEDDING_MODELS[model_key]["model_name"],
            "strategy": "parent-child",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erreur upload: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de l'indexation: {str(e)}",
        )


@router.get("/collections")
async def get_collections():
    """Récupère la liste des collections disponibles."""
    try:
        collections = qdrant_service.list_collections()
        return {"collections": collections}
    except Exception as e:
        logger.error(f"Erreur get collections: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Impossible de récupérer les collections.",
        )


@router.delete("/collections/{collection_name}")
async def delete_collection(collection_name: str):
    """Supprime une collection existante."""
    try:
        qdrant_service.delete_collection(collection_name)
        return {"message": f"Collection '{collection_name}' supprimée avec succès."}
    except Exception as e:
        logger.error(f"Erreur delete collection {collection_name}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la suppression: {str(e)}",
        )


@router.get("/models")
async def get_embedding_models():
    """Retourne la liste des modèles d'embedding disponibles."""
    return {
        "models": [
            {"key": k, "name": v["model_name"], "dimension": v["dimension"]}
            for k, v in EMBEDDING_MODELS.items()
        ]
    }
