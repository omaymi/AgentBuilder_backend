from datetime import datetime
from pydantic import BaseModel, Field, EmailStr
from typing import List, Dict, Any, Optional

# La Structure du Graphe
class NodeData(BaseModel):
    """Données d'un node"""
    label: str
    type: str
    config: Dict[str, Any]
    description: Optional[str] = None

class Node(BaseModel):
    """Définition d'un node"""
    id: str
    type: str = "custom"
    position: Dict[str, float]
    data: NodeData

class Edge(BaseModel):
    """Définition d'une connexion"""
    id: Optional[str] = None
    source: str
    target: str
    type: Optional[str] = None

# Authentification et Utilisateurs
class UserCreate(BaseModel):
    email: EmailStr
    name: Optional[str] = None
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str
    name: Optional[str] = None


# ce que le frontend envoie quand l'utilisateur clique sur "Tester l'agent"
class WorkflowExecutionRequest(BaseModel):
    """Requête d'exécution d'un workflow"""
    nodes: List[Node]
    edges: List[Edge]
    # user_settings: Dict[str, Any] = Field(default={}, description="Paramètres utilisateur")
    input: str = Field(..., description="Question ou input utilisateur")
    thread_id: str = Field(default="default-thread")
    agent_id: Optional[int] = Field(default=None, description="ID de l'agent")
    user_id: Optional[int] = Field(default=None, description="ID de l'utilisateur")
    collection: Optional[str] = Field(default="intfloat/multilingual-e5-large", description="Collection Qdrant à utiliser")

# Pour le monitoring
class ExecutionLog(BaseModel):
    """Log d'une étape d'exécution"""
    node_id: str
    node_type: str
    status: str  # "running", "success", "error" 
    message: str
    data: Optional[Dict[str, Any]] = None

# ce que le backend renvoie au frontend
class WorkflowExecutionResponse(BaseModel):
    """Réponse d'exécution d'un workflow"""
    status: str  # "success", "error"
    result: Any
    logs: List[ExecutionLog]
    error: Optional[str] = None

class HealthResponse(BaseModel):
    """Réponse du health check"""
    status: str
    qdrant_connected: bool
    hf_model: str
    embedding_model: str

class QdrantTestResponse(BaseModel):
    """Réponse du test Qdrant"""
    status: str
    collections: List[str]
    default_collection: str


