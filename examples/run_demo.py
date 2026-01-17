"""
Example script for implementing CSA News RAG system

This script demonstrates how to:
1. Load and process news data
2. Initialize the RAG system
3. Ingest data
4. Query the system
5. Get comprehensive profiles of entities
"""

import json
from pathlib import Path
from src.rag_pipeline import CSANewsRAG
from src.extraction import NewsExtractor, DataPreprocessor
from loguru import logger


def setup_logging():
    """Setup logging configuration"""
    logger.add(
        "logs/rag_system.log",
        rotation="500 MB",
        retention="10 days",
        level="INFO"
    )
    logger.info("Logging initialized")


def load_sample_data():
    """Load sample news data from JSON files"""
    logger.info("Loading sample news data...")
    
    all_news_items = []
    raw_data_path = Path("data/raw")
    
    # Look for JSON files in raw data directory
    if raw_data_path.exists():
        for json_file in raw_data_path.glob("*.json"):
            with open(json_file, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_news_items.extend(data)
                else:
                    all_news_items.append(data)
            logger.info(f"Loaded {len(data) if isinstance(data, list) else 1} items from {json_file.name}")
    
    return all_news_items


def process_data(news_items):
    """Process raw news items into chunks"""
    logger.info(f"Processing {len(news_items)} news items...")
    
    extractor = NewsExtractor()
    preprocessor = DataPreprocessor()
    
    # Convert to NewsItem objects (if they aren't already)
    processed_items = []
    for item in news_items:
        if isinstance(item, dict):
            # Assume it's a dict with required fields
            news_item = extractor.extract_from_text(
                text=item.get('content', item.get('title', '')),
                date=item.get('date', ''),
                source_url=item.get('source_url', '')
            )
            processed_items.append(news_item)
    
    # Deduplicate
    unique_items = preprocessor.deduplicate(processed_items)
    logger.info(f"After deduplication: {len(unique_items)} items")
    
    # Create chunks
    config_chunk_strategy = "news-item"  # or "hybrid"
    chunks = preprocessor.chunk_news_items(unique_items, chunk_strategy=config_chunk_strategy)
    logger.info(f"Created {len(chunks)} chunks")
    
    # Save chunks
    output_path = "data/processed/chunks.json"
    preprocessor.save_chunks(chunks, output_path)
    
    return chunks


def initialize_rag_system():
    """Initialize RAG system with optimal settings"""
    logger.info("Initializing RAG system...")
    
    rag = CSANewsRAG(
        embedding_model="all-mpnet-base-v2",
        vector_db_type="chromadb",
        retrieval_method="hybrid",
        use_reranker=True,
        use_entity_graph=True
    )
    
    return rag


def ingest_data(rag, chunks):
    """Ingest processed chunks into RAG system"""
    logger.info("Ingesting data into RAG system...")
    rag.ingest_data(chunks)


def demo_queries(rag):
    """Run example queries to demonstrate system capabilities"""
    logger.info("\n" + "="*80)
    logger.info("DEMO: Running example queries")
    logger.info("="*80 + "\n")
    
    example_queries = [
        "Who won awards in 2025?",
        "Tell me about recent promotions",
        "What are the latest publications?",
        "Who won the Rashtriya Vigyan Yuva Puraskar?",
        "Recent achievements in CSA department",
    ]
    
    for query in example_queries:
        logger.info(f"\nQuery: {query}")
        logger.info("-" * 60)
        
        result = rag.query(query, top_k=5, use_llm=False)
        
        logger.info(f"Found {result['num_results']} relevant documents")
        logger.info(f"Retrieved using: {result['retrieval_method']}")
        
        # Show top results
        for source in result['sources'][:3]:
            logger.info(f"  [{source['index']}] {source['date']} ({source['category']}) - Score: {source['relevance_score']:.2%}")


def demo_entity_search(rag):
    """Demonstrate entity search capabilities"""
    logger.info("\n" + "="*80)
    logger.info("DEMO: Entity Search and Profiles")
    logger.info("="*80 + "\n")
    
    # Search for people
    logger.info("\nSearching for people...")
    people = rag.search_entities("Arkaprava", entity_type="person")
    for person in people[:5]:
        logger.info(f"  - {person['name']} ({person['type']})")
    
    # Get profile
    if people:
        profile = rag.get_entity_profile(people[0]['name'])
        logger.info(f"\nProfile of {profile['name']}:")
        logger.info(f"  Type: {profile['type']}")
        logger.info(f"  Relations: {profile['relations']}")


def main():
    """Main execution flow"""
    setup_logging()
    
    logger.info("Starting CSA News RAG System Demo")
    logger.info("="*80)
    
    # Step 1: Load data
    news_items = load_sample_data()
    if not news_items:
        logger.warning("No sample data found. Please add JSON files to data/raw/")
        logger.info("Creating example data structure...")
        # Create example data for demonstration
        news_items = [
            {
                'title': 'Prof. Arkaprava Basu awarded Rashtriya Vigyan Yuva Puraskar 2025',
                'content': 'Prof. Arkaprava Basu from the Department of Computer Science and Automation (CSA) has been awarded the prestigious Rashtriya Vigyan Yuva Puraskar 2025 for his contributions to computer architecture research.',
                'date': 'October 2025',
                'source_url': 'https://iisc.ac.in/news'
            }
        ]
    
    # Step 2: Process data
    chunks = process_data(news_items)
    
    # Step 3: Initialize RAG
    rag = initialize_rag_system()
    
    # Step 4: Ingest data
    ingest_data(rag, chunks)
    
    # Step 5: Print system statistics
    stats = rag.get_stats()
    logger.info("\nRAG System Statistics:")
    logger.info(f"  - Embedding Model: {stats['embedding_model']}")
    logger.info(f"  - Vector DB: {stats['vector_db_type']}")
    logger.info(f"  - Retrieval Method: {stats['retrieval_method']}")
    logger.info(f"  - Total Chunks: {stats['num_chunks']}")
    logger.info(f"  - Reranker Enabled: {stats['has_reranker']}")
    logger.info(f"  - Entity Graph Enabled: {stats['has_entity_graph']}")
    
    # Step 6: Run demo queries
    demo_queries(rag)
    
    # Step 7: Demo entity search
    demo_entity_search(rag)
    
    logger.info("\n" + "="*80)
    logger.info("Demo completed successfully!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
