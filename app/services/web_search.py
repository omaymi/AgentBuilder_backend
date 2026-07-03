import logging
from typing import List, Dict, Any
from tavily import TavilyClient
from app.core.config import settings

logger = logging.getLogger(__name__)

class WebsearchService: 
    def __init__(self, api_key: str = None):
        # Utilise la clé fournie ou celle de la configuration (settings)
        self.api_key = api_key or settings.TAVILY_API_KEY
        if self.api_key:
            self.client = TavilyClient(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("TAVILY_API_KEY non configurée. La recherche web ne fonctionnera pas.")
    
    def run(self, query: str, max_results: int = 5) -> str:
        if not self.client:
            return "Erreur: Service de recherche web non configuré (TAVILY_API_KEY manquante)."
            
        try:
            # La réponse de Tavily est un dictionnaire
            response = self.client.search(query=query, max_results=max_results)
            results = response.get('results', [])
            
            if not results:
                return "Aucun résultat trouvé sur le web."

            # On formate les résultats pour que le LLM les comprenne bien
            formatted_parts = []
            for res in results:
                content = res.get('content', '')
                # Limiter le contenu de chaque résultat pour éviter de dépasser la limite de tokens
                if content and len(content) > 1500:
                    content = content[:1500] + "..."
                formatted_parts.append(f"Source: {res.get('url', 'Inconnu')}\nContenu: {content}")
            
            formatted_results = "\n\n".join(formatted_parts)
            
            # Limite globale de sécurité (environ 8000 caractères, ~2000 tokens)
            if len(formatted_results) > 8000:
                formatted_results = formatted_results[:8000] + "\n...[Contenu tronqué car trop long]"
                
            return formatted_results
        except Exception as e:
            logger.error(f"Erreur lors de la recherche web : {str(e)}")
            return f"Erreur lors de la recherche: {str(e)}"

# Instance globale (prendra la variable d'environnement TAVILY_API_KEY si présente)
websearch_service = WebsearchService()