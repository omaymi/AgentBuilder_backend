from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

class QdrantService:
    """Service pour interagir avec Qdrant"""
    
    def __init__(self):
        """Initialise la connexion Qdrant"""
        try:
            self.client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                timeout=60
            )
            self._embedding_model = None  # Lazy loading
            logger.info(f"Connexion Qdrant établie : {settings.QDRANT_URL}")
              
            # logger.info(f"Chargement du modèle d'embeddings : {settings.EMBEDDING_MODEL}")
            # self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            # logger.info("Modèle d'embeddings chargé avec succès")
            
        except Exception as e:
            logger.error(f"Erreur lors de l'initialisation de Qdrant : {str(e)}")
            raise

    @property
    def embedding_model(self):
        """Charge le modèle d'embeddings uniquement lors du premier accès"""
        if self._embedding_model is None:
            logger.info(f"⏳ Chargement du modèle d'embeddings (Lazy) : {settings.EMBEDDING_MODEL}")
            self._embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("✅ Modèle d'embeddings chargé avec succès")
        return self._embedding_model
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Génère l'embedding pour un texte
        Note: Multilingual-E5-Large nécessite le préfixe 'query: ' pour les requêtes
        """
        prefixed_text = f"query: {text}"
        # Utilise la propriété pour déclencher le chargement si nécessaire
        embedding = self.embedding_model.encode(prefixed_text, normalize_embeddings=True)
        return embedding.tolist()
    
    def search(
        self,
        query: str,
        collection_name: str = None,
        top_k: int = 5,
        score_threshold: float = 0.7,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Recherche sémantique dans Qdrant
        
        Args:
            query: Texte de la requête
            collection_name: Nom de la collection (défaut: settings.DEFAULT_COLLECTION)
            top_k: Nombre de résultats
            score_threshold: Score minimum de similarité
            filters: Filtres sur les métadonnées
        
        Returns:
            Liste de documents trouvés avec scores
        """
        if collection_name is None:
            collection_name = settings.DEFAULT_COLLECTION
        
        try:
            # Générer l'embedding de la requête
            query_vector = self.get_embedding(query)
            
            # Construire les filtres Qdrant si fournis
            qdrant_filter = None
            if filters:
                qdrant_filter = self._build_filter(filters)
            
            # Effectuer la recherche
            logger.info(f"Recherche dans la collection '{collection_name}' : {query[:50]}...")
            
            search_result = self.client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=top_k,
                using="dense",
                score_threshold=score_threshold,
                query_filter=qdrant_filter
            )
            points_trouves = search_result.points

            # Formatter les résultats
            results = []
            for hit in points_trouves:
                result = {
                    "id": hit.id,
                    "score": hit.score,
                    "content": hit.payload.get("text", hit.payload.get("content", "")),
                    "metadata": hit.payload
                }
                results.append(result)
            
            logger.info(f"Trouvé {len(results)} résultats")
            return results
            
        except Exception as e:
            logger.error(f"Erreur lors de la recherche Qdrant : {str(e)}")
            raise
    
    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """Construit un filtre Qdrant à partir d'un dictionnaire"""
        conditions = []
        
        for key, value in filters.items():
            conditions.append(
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            )
        
        return Filter(must=conditions) if conditions else None
    
    def list_collections(self) -> List[str]:
        """Liste toutes les collections disponibles"""
        try:
            collections = self.client.get_collections()
            return [col.name for col in collections.collections]
        except Exception as e:
            logger.error(f"Erreur lors de la récupération des collections : {str(e)}")
            raise
    
    def test_connection(self) -> bool:
        """Teste la connexion à Qdrant"""
        try:
            self.list_collections()
            return True
        except:
            return False

# Instance globale du service
qdrant_service = QdrantService()
