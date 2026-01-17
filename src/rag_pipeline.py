"""Main RAG Pipeline for CSA News"""

from typing import List, Dict, Optional, Tuple
from loguru import logger
import json
from datetime import datetime

from src.config import settings, config
from src.extraction import DataPreprocessor, NewsExtractor
from src.extraction.entity import EntityGraph, EntityExtractor
from src.embeddings import SentenceTransformerEmbedding, VectorDatabaseFactory
from src.retrieval import DenseRetriever, SparseRetriever, HybridRetriever, ReRanker
from src.utils import QueryEnhancer, MetadataFilter
from src.generation import AnswerGenerator


class CSANewsRAG:
    """Complete RAG system for CSA News"""
    
    def __init__(
        self,
        embedding_model: str = None,
        vector_db_type: str = None,
        retrieval_method: str = None,
        use_reranker: bool = True,
        use_entity_graph: bool = True
    ):
        """
        Initialize RAG system
        
        Args:
            embedding_model: Name of embedding model
            vector_db_type: Type of vector database
            retrieval_method: Retrieval method (dense, sparse, hybrid)
            use_reranker: Whether to use reranker
            use_entity_graph: Whether to build entity graph
        """
        cfg = config or {}
        embeddings_cfg = cfg.get('embeddings', {})
        vector_db_cfg = cfg.get('vector_database', {})
        retrieval_cfg = cfg.get('retrieval', {})

        self.embedding_model_name = embedding_model or embeddings_cfg.get('model_name', settings.embedding_model)
        self.vector_db_type = vector_db_type or vector_db_cfg.get('type', settings.vector_db_type)
        self.retrieval_method = retrieval_method or retrieval_cfg.get('method', settings.retrieval_method)
        self.use_reranker = use_reranker
        self.use_entity_graph = use_entity_graph
        
        # Initialize components
        logger.info("Initializing RAG components...")
        
        self.embedding_model = SentenceTransformerEmbedding(self.embedding_model_name)
        self.vector_db = VectorDatabaseFactory.create(
            db_type=self.vector_db_type,
            db_path=settings.vector_db_path,
            collection_name="csa_news"
        )
        
        self.reranker = ReRanker() if use_reranker else None
        self.entity_graph = EntityGraph() if use_entity_graph else None
        
        # Initialize answer generator if enabled
        generation_cfg = cfg.get('generation', {})
        self.use_generation = generation_cfg.get('enabled', False)
        self.answer_generator = None
        
        if self.use_generation:
            try:
                logger.info("Initializing LLM answer generator...")
                self.answer_generator = AnswerGenerator(
                    model_name=generation_cfg.get('model_name', 'meta-llama/Llama-3.1-8B-Instruct'),
                    temperature=generation_cfg.get('temperature', 0.3),
                    max_new_tokens=generation_cfg.get('max_new_tokens', 512),
                    device=generation_cfg.get('device', 'auto')
                )
                logger.info(f"Answer generator initialized: {self.answer_generator}")
            except Exception as e:
                logger.warning(f"Failed to initialize answer generator: {e}")
                logger.warning("Falling back to retrieval-only mode")
                self.use_generation = False
                self.answer_generator = None
        
        self.query_enhancer = QueryEnhancer()
        self.data_preprocessor = DataPreprocessor()
        
        # Retrievers (will be initialized when needed)
        self.dense_retriever = None
        self.sparse_retriever = None
        self.hybrid_retriever = None
        
        # Store all documents for retrieval
        self.documents = []
        self.chunks = []
        
        logger.info("RAG system initialized successfully")
    
    def ingest_data(self, chunks: List[Dict]) -> None:
        """
        Ingest data chunks into the RAG system
        
        Args:
            chunks: List of preprocessed chunks
        """
        logger.info(f"Starting data ingestion for {len(chunks)} chunks...")
        
        # Store chunks
        self.chunks = chunks
        
        # Extract documents text
        documents = chunks
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        doc_texts = [chunk['content'] for chunk in chunks]
        embeddings = self.embedding_model.embed(doc_texts)
        
        # Add to vector database
        logger.info("Adding to vector database...")
        self.vector_db.add_documents(chunks, embeddings)
        
        # Build entity graph
        if self.use_entity_graph:
            logger.info("Building entity graph...")
            self.entity_graph.build_from_chunks(chunks)
            stats = self.entity_graph.get_stats()
            logger.info(f"Entity graph built: {stats}")
        
        # Initialize retrievers for hybrid search
        if self.retrieval_method == "hybrid":
            logger.info("Initializing hybrid retriever...")
            self.dense_retriever = DenseRetriever(self.embedding_model, self.vector_db)
            self.sparse_retriever = SparseRetriever(chunks)  # Pass full chunks with metadata
            
            config_retrieval = config.get('retrieval', {})
            dense_weight = config_retrieval.get('dense_weight', 0.6)
            sparse_weight = config_retrieval.get('sparse_weight', 0.4)
            
            self.hybrid_retriever = HybridRetriever(
                self.dense_retriever,
                self.sparse_retriever,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight
            )
        
        logger.info("Data ingestion completed successfully")
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: User query
            top_k: Number of results to return
            filters: Metadata filters
            
        Returns:
            List of relevant documents with scores
        """
        config_retrieval = config.get('retrieval', {})
        top_k = top_k or config_retrieval.get('top_k', settings.top_k_retrieval)
        
        logger.info(f"Retrieving for query: '{query}' (top_k={top_k})")
        
        # Enhance query
        enhanced_query = self.query_enhancer.enhance_query(query)
        
        # Extract temporal filters
        temporal_filter = self.query_enhancer.extract_temporal_filters(query)
        
        # Perform retrieval based on method
        if self.retrieval_method == "hybrid":
            results = self.hybrid_retriever.retrieve(enhanced_query, top_k=top_k)
        elif self.retrieval_method == "dense":
            query_embedding = self.embedding_model.embed_single(enhanced_query)
            results = self.vector_db.search(query_embedding, top_k=top_k)
        else:
            raise ValueError(f"Unknown retrieval method: {self.retrieval_method}")
        
        # Apply filters
        if filters:
            results = MetadataFilter.apply_filter(results, filters)
        
        # Rerank if enabled
        if self.reranker:
            logger.info(f"Reranking {len(results)} results...")
            top_k_reranked = config_retrieval.get('rerank_top_k', settings.top_k_reranked)
            results = self.reranker.rerank(query, results, top_k=top_k_reranked)

        # Optional chronological sort for award queries (latest first)
        if 'award' in query.lower():
            month_map = {m: i for i, m in enumerate(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], start=1)}
            def date_key(r):
                d = r.get('metadata', {}).get('date', '')
                parts = d.split()
                if len(parts)==2 and parts[0][:3] in month_map:
                    try:
                        return (int(parts[1]), month_map.get(parts[0][:3], 0))
                    except ValueError:
                        return (0,0)
                return (0,0)
            results = sorted(results, key=date_key, reverse=True)
        
        logger.info(f"Retrieved {len(results)} documents")
        
        return results
    
    def generate_response(
        self,
        query: str,
        retrieved_docs: List[Dict],
        use_llm: bool = None
    ) -> Dict:
        """
        Generate response based on retrieved documents
        
        Args:
            query: User query
            retrieved_docs: Retrieved documents
            use_llm: Whether to use LLM for generation (None = use config default)
            
        Returns:
            Response dictionary with answer and sources
        """
        # Determine if we should use LLM
        if use_llm is None:
            use_llm = self.use_generation and self.answer_generator is not None
        
        # Format context from retrieved documents
        context_parts = []
        sources = []
        
        for idx, doc in enumerate(retrieved_docs, 1):
            content = doc.get('document', '')
            metadata = doc.get('metadata', {})
            score = doc.get('score', 0)
            
            source = {
                'index': idx,
                'date': metadata.get('date', 'Unknown'),
                'category': metadata.get('category', 'general'),
                'url': metadata.get('source_url', ''),
                'relevance_score': score,
                'content': content  # Add actual content
            }
            sources.append(source)
            
            context_parts.append(f"### [{idx}] {metadata.get('date', 'N/A')} - {metadata.get('category', 'News')}")
            context_parts.append(f"**Relevance**: {score:.2%}")
            context_parts.append(content)
            context_parts.append("")
        
        formatted_context = "\n".join(context_parts)
        
        response = {
            'query': query,
            'answer': None,
            'context_summary': formatted_context,
            'sources': sources,
            'retrieval_method': self.retrieval_method,
            'num_results': len(retrieved_docs),
            'timestamp': datetime.now().isoformat(),
            'generation_used': False
        }
        
        # Use LLM answer generation if enabled
        if use_llm and self.answer_generator:
            try:
                logger.info("Generating answer with LLM...")
                generation_cfg = config.get('generation', {})
                include_citations = generation_cfg.get('include_citations', True)
                
                generation_result = self.answer_generator.generate(
                    query=query,
                    context_docs=retrieved_docs,
                    include_citations=include_citations
                )
                
                response['answer'] = generation_result['answer']
                response['citations'] = generation_result.get('citations', [])
                response['generation_model'] = generation_result.get('model', 'unknown')
                response['generation_used'] = True
                
                logger.info(f"Generated answer with {len(generation_result.get('citations', []))} citations")
                
            except Exception as e:
                logger.error(f"Error in LLM generation: {e}")
                fallback = config.get('generation', {}).get('fallback_to_retrieval', True)
                if fallback:
                    logger.info("Falling back to retrieval-only results")
                    response['generation_error'] = str(e)
                else:
                    response['answer'] = f"Error generating answer: {str(e)}"
        
        return response
    
    def query(
        self,
        query: str,
        top_k: int = None,
        use_llm: bool = False,
        filters: Optional[Dict] = None
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve and generate
        
        Args:
            query: User query
            top_k: Number of results to retrieve
            use_llm: Whether to use LLM for generation
            filters: Metadata filters
            
        Returns:
            Complete response with answer and sources
        """
        logger.info(f"Processing query: '{query}'")
        
        # Retrieve
        retrieved_docs = self.retrieve(query, top_k=top_k, filters=filters)
        
        # Generate
        response = self.generate_response(query, retrieved_docs, use_llm=use_llm)
        
        return response
    
    def search_entities(self, query: str, entity_type: Optional[str] = None) -> List[Dict]:
        """
        Search for entities (people, awards, etc.)
        
        Args:
            query: Search query
            entity_type: Type of entity to search for
            
        Returns:
            List of matching entities
        """
        if not self.entity_graph:
            logger.warning("Entity graph not enabled")
            return []
        
        logger.info(f"Searching entities for: '{query}' (type: {entity_type})")
        results = self.entity_graph.search_entities(query, entity_type=entity_type)
        
        return results
    
    def get_entity_profile(self, entity_name: str) -> Optional[Dict]:
        """
        Get comprehensive profile of an entity
        
        Args:
            entity_name: Name of entity
            
        Returns:
            Entity profile or None
        """
        if not self.entity_graph:
            logger.warning("Entity graph not enabled")
            return None
        
        profile = self.entity_graph.get_entity_profile(entity_name)
        return profile
    
    def get_stats(self) -> Dict:
        """Get statistics about the RAG system"""
        stats = {
            'embedding_model': self.embedding_model_name,
            'vector_db_type': self.vector_db_type,
            'retrieval_method': self.retrieval_method,
            'num_chunks': len(self.chunks),
            'vector_db': self.vector_db.get_collection_stats(),
            'has_reranker': self.reranker is not None,
            'has_entity_graph': self.entity_graph is not None,
        }
        
        if self.entity_graph:
            stats['entity_graph'] = self.entity_graph.get_stats()
        
        return stats
    
    def reset(self) -> None:
        """Reset the RAG system (clear all data)"""
        logger.info("Resetting RAG system...")
        self.vector_db.delete_all()
        self.chunks = []
        self.documents = []
        if self.entity_graph:
            self.entity_graph = EntityGraph()
        logger.info("RAG system reset completed")
