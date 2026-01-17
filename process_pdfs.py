"""
Process PDF files and ingest into RAG system

This script:
1. Extracts text from PDF files in data/raw/
2. Processes and structures the data
3. Ingests into the RAG system
4. Runs example queries
"""

import sys
from pathlib import Path
import json
from loguru import logger

# Setup logging
logger.remove()
logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>")
logger.add("logs/pdf_processing.log", rotation="500 MB", retention="10 days", level="INFO")

from src.extraction.pdf_parser import PDFExtractor
from src.extraction import NewsExtractor, DataPreprocessor
from src.rag_pipeline import CSANewsRAG


def main():
    """Main processing pipeline"""
    
    logger.info("="*80)
    logger.info("CSA News RAG System - PDF Processing")
    logger.info("="*80)
    
    # Step 1: Extract text from PDFs
    logger.info("\n📄 Step 1: Extracting text from PDF files...")
    pdf_dir = "data/raw"
    
    try:
        all_news_items = PDFExtractor.extract_all_pdfs(pdf_dir)
        logger.info(f"✓ Extracted {len(all_news_items)} news items from PDFs")
    except ImportError as e:
        logger.error("PDF libraries not installed!")
        logger.info("Installing required packages...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "PyPDF2", "pdfplumber"])
        logger.info("✓ Packages installed. Please run this script again.")
        return
    except Exception as e:
        logger.error(f"Error extracting PDFs: {e}")
        return
    
    if not all_news_items:
        logger.warning("No news items extracted. Please check your PDF files.")
        return
    
    # Step 2: Process into structured format
    logger.info("\n🔧 Step 2: Processing and structuring data...")
    extractor = NewsExtractor()
    preprocessor = DataPreprocessor()
    
    news_items = []
    for item in all_news_items:
        try:
            news_item = extractor.extract_from_text(
                text=item['content'],
                date=item.get('date', 'Unknown'),
                source_url=item.get('source_file', 'PDF')
            )
            news_items.append(news_item)
        except Exception as e:
            logger.error(f"Error processing item: {e}")
    
    logger.info(f"✓ Processed {len(news_items)} news items")
    
    # Deduplicate
    unique_items = preprocessor.deduplicate(news_items)
    logger.info(f"✓ After deduplication: {len(unique_items)} unique items")
    
    # Create chunks
    chunks = preprocessor.chunk_news_items(unique_items, chunk_strategy="news-item")
    logger.info(f"✓ Created {len(chunks)} chunks")
    
    # Save chunks
    output_path = "data/processed/chunks.json"
    preprocessor.save_chunks(chunks, output_path)
    logger.info(f"✓ Saved chunks to {output_path}")
    
    # Step 3: Initialize RAG system
    logger.info("\n🚀 Step 3: Initializing RAG system...")
    rag = CSANewsRAG(
        embedding_model="all-MiniLM-L6-v2",  # Fast model for initial testing
        vector_db_type="chromadb",
        retrieval_method="hybrid",
        use_reranker=False,  # Disable for speed in first run
        use_entity_graph=True
    )
    logger.info("✓ RAG system initialized")
    
    # Step 4: Ingest data
    logger.info("\n📥 Step 4: Ingesting data into RAG system...")
    logger.info("This may take a few minutes for embedding generation...")
    rag.ingest_data(chunks)
    logger.info("✓ Data ingestion complete!")
    
    # Step 5: Show statistics
    logger.info("\n📊 Step 5: System Statistics")
    stats = rag.get_stats()
    logger.info(f"  • Embedding Model: {stats['embedding_model']}")
    logger.info(f"  • Vector DB: {stats['vector_db_type']}")
    logger.info(f"  • Retrieval Method: {stats['retrieval_method']}")
    logger.info(f"  • Total Chunks: {stats['num_chunks']}")
    logger.info(f"  • Reranker: {stats['has_reranker']}")
    logger.info(f"  • Entity Graph: {stats['has_entity_graph']}")
    
    if 'entity_graph' in stats:
        eg = stats['entity_graph']
        logger.info(f"\n  Entity Graph:")
        logger.info(f"    • Total Entities: {eg['total_entities']}")
        logger.info(f"    • By Type: {eg['by_type']}")
        logger.info(f"    • Relations: {eg['total_relations']}")
    
    # Step 6: Run example queries
    logger.info("\n" + "="*80)
    logger.info("🔍 Step 6: Running Example Queries")
    logger.info("="*80)
    
    example_queries = [
        "Who won awards recently?",
        "What are the latest achievements?",
        "Tell me about promotions",
        "Recent research publications",
        "New faculty appointments"
    ]
    
    for query in example_queries:
        logger.info(f"\n📝 Query: {query}")
        logger.info("-" * 60)
        
        try:
            result = rag.query(query, top_k=3, use_llm=False)
            
            logger.info(f"Found {result['num_results']} relevant documents:")
            for source in result['sources']:
                logger.info(f"  [{source['index']}] {source['date']} - {source['category'].upper()}")
                logger.info(f"      Relevance: {source['relevance_score']:.1%}")
        except Exception as e:
            logger.error(f"Error processing query: {e}")
    
    # Step 7: Success message
    logger.info("\n" + "="*80)
    logger.info("✅ SUCCESS! Your RAG system is ready!")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("  1. Try interactive mode:")
    logger.info("     python examples/interactive_cli.py")
    logger.info("\n  2. Explore in Jupyter:")
    logger.info("     jupyter notebook notebooks/rag_exploration.ipynb")
    logger.info("\n  3. Query from Python:")
    logger.info("     from src.rag_pipeline import CSANewsRAG")
    logger.info("     rag = CSANewsRAG()")
    logger.info("     # Load existing data")
    logger.info("     from src.extraction import DataPreprocessor")
    logger.info("     preprocessor = DataPreprocessor()")
    logger.info("     chunks = preprocessor.load_chunks('data/processed/chunks.json')")
    logger.info("     rag.ingest_data(chunks)")
    logger.info("     result = rag.query('Your question here')")
    logger.info("\n" + "="*80)


if __name__ == "__main__":
    main()
