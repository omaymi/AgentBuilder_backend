from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import execution
from app.api.routes import auth
from app.api.routes import vector_routes
from app.core.config import settings
import logging
import uvicorn
from app.db.database import create_db_and_tables
from contextlib import asynccontextmanager
from app.services.qdrant_service import qdrant_service

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestionnaire de cycle de vie de l'application (Démarrage et Arrêt)"""
    # ACTIONS AU DÉMARRAGE
    # create_db_and_tables()
    # print("✅ Tables PostgreSQL créées avec succès !")
    # logger.info("=" * 60)
    logger.info("🚀 Agent Builder Backend - Démarrage")
    logger.info("=" * 60)
    logger.info(f" Qdrant URL: {settings.QDRANT_URL}")
    logger.info(f" Collection par défaut: {settings.DEFAULT_COLLECTION}")
    logger.info("=" * 60)
    
    # Test de connexion Qdrant
    try:
        collections = qdrant_service.list_collections()
        logger.info(f"✅ Qdrant connecté - Collections: {', '.join(collections)}")
    except Exception as e:
        logger.error(f"❌ Erreur Qdrant : {str(e)}")
    
    logger.info("=" * 60)
    
    yield  # L'application tourne ici
    
    # ACTIONS À L'ARRÊT
    logger.info("🛑 Agent Builder Backend - Arrêt")

# Créer l'application FastAPI
app = FastAPI(
    title="Agent Builder Backend",
    description="Backend pour la plateforme de construction d'agents IA avec LangGraph",
    version="1.0.0",
    debug=settings.DEBUG,
    lifespan=lifespan
)

# @app.on_event("startup")
# async def startup_event():
#     """Actions au démarrage de l'application"""
#     create_db_and_tables()
#     print("✅ Tables PostgreSQL créées avec succès !")
#     logger.info("=" * 60)
#     logger.info("🚀 Agent Builder Backend - Démarrage")
#     logger.info("=" * 60)
#     logger.info(f"📊 Qdrant URL: {settings.QDRANT_URL}")
#     # logger.info(f"🤖 Modèle LLM: {settings.HF_MODEL}")
#     # logger.info(f"🔤 Modèle Embeddings: {settings.EMBEDDING_MODEL}")
#     logger.info(f"📁 Collection par défaut: {settings.DEFAULT_COLLECTION}")
#     logger.info("=" * 60)
    
#     # Test de connexion Qdrant
#     try:
#         from app.services.qdrant_service import qdrant_service
#         collections = qdrant_service.list_collections()
#         logger.info(f"✅ Qdrant connecté - Collections: {', '.join(collections)}")
#     except Exception as e:
#         logger.error(f"❌ Erreur Qdrant : {str(e)}")
    
#     logger.info("=" * 60)

# @app.on_event("shutdown")
# async def shutdown_event():
#     """Actions à l'arrêt de l'application"""
#     logger.info("🛑 Agent Builder Backend - Arrêt")

# Configuration CORS pour permettre les requêtes depuis le frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclure les routes
app.include_router(execution.router)
app.include_router(auth.router)
app.include_router(vector_routes.router)

@app.get("/")
async def root():
    """
    Endpoint racine - Informations de base sur l'API
    """
    return {
        "message": "Agent Builder Backend API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/api/health"
    }

if __name__ == "__main__":

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
