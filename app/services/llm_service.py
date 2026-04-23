from huggingface_hub import InferenceClient
from typing import List, Dict, Any, Optional
from app.core.config import settings
import logging
from typing import Literal
from pydantic import BaseModel, Field
import json

logger = logging.getLogger(__name__)

class LLMService:
    """Service pour les appels LLM via Hugging Face Inference API"""
    
    def __init__(self):
        """Initialise le client Hugging Face"""
        try:
            self.client = InferenceClient(
                model=settings.HF_MODEL,
                token=settings.HF_TOKEN
            )
            self.model_name = settings.HF_MODEL
            logger.info(f"Client Hugging Face initialisé avec le modèle : {self.model_name}")
            pass
        except Exception as e:
            logger.error(f"Erreur lors de l'initialisation du client HF : {str(e)}")
            raise
    
    # j utilise ca dans generate_with_context
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        history: Optional[List[Dict[str, str]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Génère une réponse avec le LLM en mode Chat (Conversational)"""
        try:
            # Préparation des messages pour le mode Chat
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            # Ajout de l'historique formatté pour HuggingFace
            if history:
                for msg in history:
                    messages.append({"role": msg["role"], "content": msg["content"]})
                    
            messages.append({"role": "user", "content": prompt})

            logger.info(f"Appel LLM (Chat) - Prompt : {prompt[:100]}...")

            # Utilisation de chat_completion pour éviter l'erreur de tâche supportée
            response = self.client.chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                **kwargs
            )

            # Extraction du contenu de la réponse
            result = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if hasattr(response, 'usage') else 0
            
            logger.info(f"Réponse LLM reçue : {len(result)} caractères, {tokens_used} tokens")
            return {"content": result, "tokens": tokens_used}
            
        except Exception as e:
            logger.error(f"Erreur lors de l'appel LLM : {str(e)}")
            raise

# et ca dans route_question 
    def generate_json(self, prompt: str, schema_name: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """Génère une réponse forcée en JSON pour le Router"""
        if not system_prompt:
            system_prompt = f"""Tu es un routeur logique. Tu dois répondre UNIQUEMENT avec un objet JSON.
            Format attendu: {{"next_step": "search"}} ou {{"next_step": "general"}}.
            - 'search' : Si la question demande des infos techniques, des faits précis ou des documents.
            - 'general' : Si c'est une salutation, une question vague ou une discussion simple.
            Réponds uniquement en JSON."""

        try:
            # On utilise response_format pour forcer le JSON si le modèle le supporte
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=60,
                temperature=0.1, # Très bas pour être précis
                response_format={"type": "json_object"} 
            )
            
            content = response.choices[0].message.content
            return json.loads(content) # On transforme le texte en dictionnaire Python
            
        except Exception as e:
            logger.error(f"Erreur lors du routing JSON : {e}")
            return {"next_step": "general"} # Repli sécurisé

    def generate_with_context(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """Génère une réponse en utilisant des documents de contexte (RAG)"""
        context_text = self._build_context(context_documents)
        
        default_system_prompt = """Tu es un assistant IA utile et précis. 
Utilise le contexte fourni pour répondre à la question de l'utilisateur.
Si le contexte ne contient pas l'information, dis-le clairement.
Réponds de manière concise et précise."""
        
        final_system_prompt = system_prompt or default_system_prompt
        
        rag_prompt = f"Contexte:\n{context_text}\n\nQuestion: {query}\n\nRéponse:"
        
        return self.generate(
            prompt=rag_prompt,
            system_prompt=final_system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            history=history
        )
    
    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """Construit le texte de contexte à partir des documents"""
        if not documents:
            return "Aucun contexte disponible."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            content = doc.get("content", "")
            score = doc.get("score", 0)
            context_parts.append(f"[Document {i} - Score: {score:.2f}]\n{content}")
        
        return "\n\n".join(context_parts)

# Instance globale du service
llm_service = LLMService()