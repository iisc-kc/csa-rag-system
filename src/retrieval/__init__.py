"""Retrieval strategies for RAG system"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from rank_bm25 import BM25Okapi
from loguru import logger
from abc import ABC, abstractmethod


class RetrieverBase(ABC):
    """Base class for retrievers"""
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve relevant documents"""
        pass


class DenseRetriever(RetrieverBase):
    """Dense retrieval using vector similarity"""
    
    def __init__(self, embedding_model, vector_db):
        """
        Initialize dense retriever
        
        Args:
            embedding_model: Embedding model instance
            vector_db: Vector database instance
        """
        self.embedding_model = embedding_model
        self.vector_db = vector_db
        logger.info("Initialized Dense Retriever")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve using vector similarity"""
        query_embedding = self.embedding_model.embed_single(query)
        results = self.vector_db.search(query_embedding, top_k=top_k)
        
        for result in results:
            result['score'] = 1 - result.get('distance', 0)  # Convert distance to similarity
        
        return results


class SparseRetriever(RetrieverBase):
    """Sparse retrieval using BM25"""
    
    def __init__(self, documents: List[Dict]):
        """
        Initialize BM25 retriever
        
        Args:
            documents: List of document dictionaries with 'content' and 'metadata'
        """
        # Extract text and store full documents
        self.documents = documents
        doc_texts = [doc.get('content', doc.get('document', '')) if isinstance(doc, dict) else str(doc) 
                     for doc in documents]
        
        # Tokenize documents
        tokenized_docs = [doc.lower().split() for doc in doc_texts]
        self.bm25 = BM25Okapi(tokenized_docs)
        logger.info(f"Initialized BM25 Retriever with {len(documents)} documents")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve using BM25"""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = self.documents[idx]
                # Handle both dict and string documents
                if isinstance(doc, dict):
                    results.append({
                        "id": doc.get('id', f"bm25_{idx}"),
                        "document": doc.get('content', doc.get('document', '')),
                        "metadata": doc.get('metadata', {}),
                        "score": float(scores[idx]),
                        "rank": len(results)
                    })
                else:
                    results.append({
                        "id": f"bm25_{idx}",
                        "document": str(doc),
                        "metadata": {},
                        "score": float(scores[idx]),
                        "rank": len(results)
                    })
        
        return results


class HybridRetriever(RetrieverBase):
    """Hybrid retrieval combining dense and sparse methods"""
    
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4
    ):
        """
        Initialize hybrid retriever
        
        Args:
            dense_retriever: Dense retriever instance
            sparse_retriever: Sparse retriever instance
            dense_weight: Weight for dense results (0-1)
            sparse_weight: Weight for sparse results (0-1)
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        logger.info(f"Initialized Hybrid Retriever with weights - Dense: {dense_weight}, Sparse: {sparse_weight}")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Retrieve using hybrid approach"""
        # Get results from both retrievers
        dense_results = self.dense_retriever.retrieve(query, top_k=top_k*2)
        sparse_results = self.sparse_retriever.retrieve(query, top_k=top_k*2)
        
        # Normalize scores to 0-1 range
        dense_scores = {r['id']: r.get('score', 0) for r in dense_results}
        sparse_scores = {r['id']: r.get('score', 0) for r in sparse_results}
        
        if dense_scores:
            max_dense = max(dense_scores.values()) or 1
            dense_scores = {k: v/max_dense for k, v in dense_scores.items()}
        
        if sparse_scores:
            max_sparse = max(sparse_scores.values()) or 1
            sparse_scores = {k: v/max_sparse for k, v in sparse_scores.items()}
        
        # Combine results
        query_lower = query.lower()
        combined = {}
        
        for result in dense_results:
            doc_id = result['id']
            combined[doc_id] = {
                'document': result['document'],
                'dense_score': dense_scores.get(doc_id, 0),
                'sparse_score': 0,
                'metadata': result.get('metadata', {})
            }
        
        for result in sparse_results:
            doc_id = result['id']
            if doc_id not in combined:
                combined[doc_id] = {
                    'document': result['document'],
                    'dense_score': 0,
                    'sparse_score': sparse_scores.get(doc_id, 0),
                    'metadata': result.get('metadata', {})
                }
            else:
                combined[doc_id]['sparse_score'] = sparse_scores.get(doc_id, 0)
        
        # Calculate hybrid scores
        for doc_id, data in combined.items():
            hybrid_score = (
                self.dense_weight * data['dense_score'] +
                self.sparse_weight * data['sparse_score']
            )

            # Heuristic boost: if query asks about joining/appointments, favor docs mentioning joins/welcomes
            if any(trigger in query_lower for trigger in ['join', 'joins', 'joined', 'appointment', 'welcome']):
                doc_text = data.get('document', '').lower()
                if any(key in doc_text for key in ['join', 'joins', 'joined', 'welcomes', 'welcome']):
                    hybrid_score += 0.3
            data['score'] = hybrid_score
        
        # Sort by hybrid score and return top-k
        sorted_results = sorted(
            [
                {
                    'id': doc_id,
                    'document': data['document'],
                    'score': data['score'],
                    'metadata': data['metadata'],
                    'retrieval_method': 'hybrid'
                }
                for doc_id, data in combined.items()
            ],
            key=lambda x: x['score'],
            reverse=True
        )[:top_k]
        
        return sorted_results


class ReRanker:
    """Re-rank retrieved results using cross-encoder models"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cuda"):
        """
        Initialize reranker with GPU-optimized model
        
        Args:
            model_name: Name of the cross-encoder model (bge-reranker-v2-m3 for best quality)
            device: Device to run on (cuda for H200 GPU)
        """
        try:
            from sentence_transformers import CrossEncoder
            import torch
            
            # Auto-detect CUDA availability
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA not available, falling back to CPU")
                device = "cpu"
            
            logger.info(f"Loading reranker model: {model_name} on {device}")
            self.model = CrossEncoder(model_name, device=device, max_length=512)
            self.device = device
            logger.info(f"Reranker model loaded successfully on {device}")
        except ImportError:
            logger.warning("Cross-encoder not available. Install: pip install sentence-transformers")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading reranker: {e}")
            self.model = None
    
    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5
    ) -> List[Dict]:
        """
        Re-rank documents based on relevance to query
        
        Args:
            query: User query
            documents: List of retrieved documents
            top_k: Number of top results to return
            
        Returns:
            Re-ranked documents
        """
        if self.model is None:
            logger.warning("Reranker not available, returning original order")
            return documents[:top_k]
        
        if not documents:
            return []
        
        # Prepare document texts
        doc_texts = [doc.get('document', '') for doc in documents]
        
        # Create query-document pairs
        pairs = [[query, doc[:512]] for doc in doc_texts]  # Truncate for speed
        
        # Get scores
        try:
            scores = self.model.predict(pairs, show_progress_bar=False)
            
            # Add rerank scores to documents
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = float(score)
                # Keep original score as well
                doc['original_score'] = doc.get('score', 0)
                doc['score'] = float(score)  # Use rerank score as new score
            
            # Sort by rerank score
            reranked = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)[:top_k]
            
            logger.info(f"Reranked {len(documents)} documents, returned top {len(reranked)}")
            
            return reranked
        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            return documents[:top_k]
