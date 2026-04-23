from datetime import datetime
from typing import Optional, List
from sqlmodel import Field, SQLModel, create_engine, Session, select
from sqlmodel import Relationship
import secrets


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    name: Optional[str] = Field(default=None)
    hashed_password: str
    is_active: bool = Field(default=True)
    # Lien vers ses messages (Relation)
    messages: List["ChatMessage"] = Relationship(back_populates="user")
    agents: List["Agent"] = Relationship(back_populates="user")

class Agent(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    description: str
    graph_data: str = Field(default="{}")
    user_id: int = Field(foreign_key="user.id")
    # --- Champs de publication ---
    is_published: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None, index=True)
    published_at: Optional[datetime] = Field(default=None)
    
    user: Optional[User] = Relationship(back_populates="agents")
    messages: List["ChatMessage"] = Relationship(back_populates="agent")
    executions: List["AgentExecution"] = Relationship(back_populates="agent")

# Modèle de la table
class ChatMessage(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    thread_id: str = Field(index=True) # Identifiant de la conv
    role: str # "user" ou "assistant"
    content: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    # La clé étrangère qui relie le message à l'utilisateur
    user_id: int = Field(foreign_key="user.id")
    # Lien vers l'utilisateur (Relation)
    user: Optional[User] = Relationship(back_populates="messages")
    agent_id: int = Field(foreign_key="agent.id")
    agent: Optional[Agent] = Relationship(back_populates="messages")

class AgentExecution(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    agent_id: int = Field(foreign_key="agent.id")
    status: str # "success" ou "error"
    duration: float # en secondes
    error_message: Optional[str] = Field(default=None)
    tokens_used: Optional[int] = Field(default=0)
    router_decision: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    agent: Optional[Agent] = Relationship(back_populates="executions")

# Configuration de la connexion 
DATABASE_URL = "postgresql://user_agent:password_agent@localhost:5432/agent_db"
engine = create_engine(DATABASE_URL)

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

# def reset_database():
#     # 1. Supprime toutes les tables existantes définies dans SQLModel.metadata
#     SQLModel.metadata.drop_all(engine)
#     print("Tables supprimées avec succès.")
    
#     # 2. Recrée les tables avec la nouvelle structure
#     SQLModel.metadata.create_all(engine)
#     print("Tables recréées avec succès.")

def save_agent(name: str, description: str, user_id: int):
    with Session(engine) as session:
        agent = Agent(name=name, description=description, user_id=user_id)
        session.add(agent)
        session.commit()
        session.refresh(agent)
        return agent

def get_all_agents_for_user(user_id: int):
    with Session(engine) as session:
        statement = select(Agent).where(Agent.user_id == user_id)
        results = session.exec(statement).all()
        return results

def get_agent_by_id(agent_id: int):
    with Session(engine) as session:
        statement = select(Agent).where(Agent.id == agent_id)
        result = session.exec(statement).first()
        return result

def update_agent_graph(agent_id: int, graph_data: str):
    with Session(engine) as session:
        agent = session.get(Agent, agent_id)
        if agent:
            agent.graph_data = graph_data
            session.add(agent)
            session.commit()
            session.refresh(agent)
            return agent
        return None



def save_message(thread_id: str, role: str, content: str, user_id: int = None, agent_id: int = None):
    with Session(engine) as session:
        msg = ChatMessage(thread_id=thread_id, role=role, content=content, user_id=user_id, agent_id=agent_id)
        session.add(msg)
        session.commit()

def get_chat_history(thread_id: str, limit: int = 6) -> List[ChatMessage]:
    with Session(engine) as session:
        statement = select(ChatMessage).where(ChatMessage.thread_id == thread_id).order_by(ChatMessage.created_at.desc()).limit(limit)
        results = session.exec(statement).all()
        return list(reversed(results)) # On remet dans l'ordre chronologiqu

def get_unique_threads(user_id: int, agent_id: int) -> List[str]:
    """Récupère tous les thread_ids uniques pour un utilisateur et un agent"""
    with Session(engine) as session:
        # On sélectionne les threads distincts de l'utilisateur pour cet agent
        statement = select(ChatMessage.thread_id).where(
            ChatMessage.user_id == user_id, 
            ChatMessage.agent_id == agent_id
        ).distinct()
        results = session.exec(statement).all()
        return [str(row) for row in results] # Convertit en liste simple de strings


# Appel de la fonction (à ne faire qu'une seule fois pour reset)
# if __name__ == "__main__":
#     reset_database()