from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Configuration de l'application"""
    
    # Qdrant
    QDRANT_URL: str
    QDRANT_API_KEY: str
    DEFAULT_COLLECTION: str = "docs_sem_snowflake_e5"
    
    # Hugging Face
    HF_TOKEN: str
    HF_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"
    
    # Embeddings
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-large"
    
    # Tavily
    TAVILY_API_KEY: str
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
