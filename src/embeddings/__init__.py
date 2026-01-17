"""Embedding models and vector database management"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod
from sentence_transformers import SentenceTransformer
from loguru import logger
import chromadb
from chromadb.config import Settings as ChromaSettings
from pathlib import Path


class EmbeddingModel(ABC):
    """Abstract base class for embedding models"""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts"""
        pass
    
    @abstractmethod
    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        pass


class SentenceTransformerEmbedding(EmbeddingModel):
    """Sentence Transformers based embeddings"""
    
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda"):
        """
        Initialize embedding model
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run on ('cuda' for H200 GPU, or 'cpu')
        """
        import torch
        
        # Auto-detect CUDA availability
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device = "cpu"
        
        self.model_name = model_name
        self.device = device
        logger.info(f"Loading embedding model: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Embedding dimension: {self.dimension}")
    
    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            
        Returns:
            Array of embeddings (n_texts, embedding_dim)
        """
        embeddings = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True)
        return embeddings
    
    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.model.encode([text])[0]


class VectorDatabase(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add_documents(self, documents: List[Dict], embeddings: np.ndarray) -> None:
        """Add documents with their embeddings"""
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        pass
    
    @abstractmethod
    def delete_all(self) -> None:
        """Delete all documents from database"""
        pass


class ChromaVectorDatabase(VectorDatabase):
    """ChromaDB vector database implementation"""
    
    def __init__(self, db_path: str = "./data/vector_db", collection_name: str = "csa_news"):
        """
        Initialize ChromaDB
        
        Args:
            db_path: Path to store the database
            collection_name: Name of the collection
        """
        self.db_path = db_path
        self.collection_name = collection_name
        
        Path(db_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize Chroma client (new persistent client API)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Initialized ChromaDB at {db_path} with collection '{collection_name}'")
    
    def add_documents(self, documents: List[Dict], embeddings: np.ndarray) -> None:
        """
        Add documents with their embeddings to ChromaDB
        
        Args:
            documents: List of document dictionaries with 'content', 'title', 'metadata'
            embeddings: Numpy array of embeddings
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        
        ids = [doc.get("chunk_id", f"doc_{i}") for i, doc in enumerate(documents)]
        
        # Clean metadata - ChromaDB doesn't accept lists
        metadatas = []
        for doc in documents:
            metadata = doc.get("metadata", {})
            clean_metadata = {}
            for key, value in metadata.items():
                if isinstance(value, list):
                    # Convert lists to comma-separated strings
                    clean_metadata[key] = ", ".join(str(v) for v in value) if value else ""
                elif value is not None:
                    clean_metadata[key] = value
            metadatas.append(clean_metadata)
        
        documents_text = [doc.get("content", "") for doc in documents]
        
        # Convert embeddings to list format required by Chroma
        embeddings_list = embeddings.tolist()
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            documents=documents_text,
            metadatas=metadatas
        )
        
        logger.info(f"Added {len(documents)} documents to ChromaDB")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        where_filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            where_filter: Metadata filter
            
        Returns:
            List of matching documents with scores
        """
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_filter
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids']) > 0:
            for idx, doc_id in enumerate(results['ids'][0]):
                formatted_results.append({
                    "id": doc_id,
                    "document": results['documents'][0][idx],
                    "metadata": results['metadatas'][0][idx],
                    "distance": results['distances'][0][idx] if 'distances' in results else 0,
                })
        
        return formatted_results
    
    def delete_all(self) -> None:
        """Delete all documents from collection"""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        logger.info("Cleared all documents from ChromaDB")
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "db_path": self.db_path
        }


class VectorDatabaseFactory:
    """Factory for creating vector database instances"""
    
    @staticmethod
    def create(db_type: str = "chromadb", **kwargs) -> VectorDatabase:
        """
        Create a vector database instance
        
        Args:
            db_type: Type of database ('chromadb', 'faiss')
            **kwargs: Additional arguments for the database
            
        Returns:
            VectorDatabase instance
        """
        if db_type.lower() == "chromadb":
            return ChromaVectorDatabase(**kwargs)
        elif db_type.lower() == "faiss":
            logger.warning("FAISS support not yet implemented")
            raise NotImplementedError("FAISS support coming soon")
        else:
            raise ValueError(f"Unknown database type: {db_type}")
