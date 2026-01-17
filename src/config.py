"""Configuration management for CSA News RAG System"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field
import yaml


class Settings(BaseSettings):
    """Application settings loaded from environment and config file"""
    
    # OpenAI Configuration
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4", env="OPENAI_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", env="OPENAI_EMBEDDING_MODEL")
    
    # Vector Database Configuration
    vector_db_path: str = Field(default="./data/vector_db", env="VECTOR_DB_PATH")
    vector_db_type: str = Field(default="chromadb", env="VECTOR_DB_TYPE")
    
    # Embedding Configuration
    embedding_model: str = Field(default="all-mpnet-base-v2", env="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=768, env="EMBEDDING_DIMENSION")
    
    # Retrieval Configuration
    top_k_retrieval: int = Field(default=20, env="TOP_K_RETRIEVAL")
    top_k_reranked: int = Field(default=5, env="TOP_K_RERANKED")
    retrieval_method: str = Field(default="hybrid", env="RETRIEVAL_METHOD")
    
    # Data Configuration
    data_path: str = Field(default="./data/processed", env="DATA_PATH")
    raw_data_path: str = Field(default="./data/raw", env="RAW_DATA_PATH")
    
    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


def load_config() -> dict:
    """Load configuration from YAML file"""
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


settings = Settings()
config = load_config()
