#!/bin/bash
# Project structure visualization

cat << 'EOF'
CSA News RAG System - Project Structure
========================================

csa-rag-system/
│
├── 📋 Documentation & Configuration
│   ├── README.md                    # Comprehensive guide (60+ sections)
│   ├── QUICKSTART.md                # 5-minute setup guide
│   ├── DEPLOYMENT.md                # Production deployment options
│   ├── STATUS.md                    # Project status & overview
│   ├── IMPLEMENTATION_COMPLETE.md   # Completion report
│   ├── config.yaml                  # Configuration file with all settings
│   ├── .env.example                 # Environment variables template
│   ├── requirements.txt              # Python dependencies (40+ packages)
│   └── setup.sh                     # Automated setup script
│
├── 📁 Source Code (src/)
│   ├── __init__.py
│   ├── config.py                   # Configuration management
│   ├── rag_pipeline.py             # Main RAG orchestrator (400+ lines)
│   │
│   ├── extraction/                 # Data Processing
│   │   ├── __init__.py            # Data extraction & preprocessing (600+ lines)
│   │   │                          # - NewsExtractor
│   │   │                          # - DataPreprocessor
│   │   │                          # - Chunking strategies
│   │   └── entity.py              # Entity extraction & linking (400+ lines)
│   │                              # - EntityExtractor
│   │                              # - EntityGraph
│   │                              # - Entity relationships
│   │
│   ├── embeddings/                 # Vector Database
│   │   └── __init__.py            # Embeddings & vector DB (300+ lines)
│   │                              # - SentenceTransformerEmbedding
│   │                              # - ChromaVectorDatabase
│   │                              # - VectorDatabaseFactory
│   │
│   ├── retrieval/                  # Retrieval Strategies
│   │   └── __init__.py            # Retrieval methods (400+ lines)
│   │                              # - DenseRetriever
│   │                              # - SparseRetriever (BM25)
│   │                              # - HybridRetriever
│   │                              # - ReRanker
│   │
│   └── utils/                      # Utilities
│       └── __init__.py            # Query enhancement & filtering (300+ lines)
│                                  # - QueryEnhancer
│                                  # - MetadataFilter
│
├── 📊 Data Directories
│   ├── data/
│   │   ├── raw/                   # Place HTML/JSON news files here
│   │   ├── processed/             # Processed chunks (JSON)
│   │   └── vector_db/             # ChromaDB database files
│   │
│   ├── logs/                      # Application logs
│   └── backups/                   # Backup files
│
├── 🚀 Examples & Demos
│   ├── examples/
│   │   ├── __init__.py
│   │   ├── run_demo.py            # Complete demo (300+ lines)
│   │   │                          # - Load & process data
│   │   │                          # - Initialize RAG
│   │   │                          # - Run example queries
│   │   │                          # - Show entity search
│   │   │
│   │   └── interactive_cli.py      # Interactive CLI (250+ lines)
│   │                              # - query command
│   │                              # - entity search
│   │                              # - profile lookup
│   │
│   └── notebooks/
│       └── rag_exploration.ipynb   # Jupyter notebook
│                                  # - Step-by-step tutorial
│                                  # - All components explained
│                                  # - Benchmarking examples

File Statistics:
================
- Total Python files: 11
- Total lines of code: 2000+
- Total documentation: 100+ pages
- Configuration files: 3
- Example scripts: 2
- Jupyter notebooks: 1
- Documentation files: 5

Core Components Summary:
========================

1. Data Extraction (extraction/__init__.py)
   - NewsItem dataclass for structured data
   - NewsExtractor for HTML/text parsing
   - Date parsing (multiple formats)
   - Category classification
   - DataPreprocessor for chunking & deduplication

2. Entity Management (extraction/entity.py)
   - EntityExtractor for NER
   - EntityGraph for knowledge representation
   - Relationship building
   - Entity search and profiles

3. Embeddings (embeddings/__init__.py)
   - SentenceTransformer integration
   - ChromaDB vector database
   - Configurable embedding models
   - Metadata support

4. Retrieval (retrieval/__init__.py)
   - Dense retrieval (vector similarity)
   - Sparse retrieval (BM25)
   - Hybrid retrieval (combines both)
   - Cross-encoder reranking

5. Query Processing (utils/__init__.py)
   - Temporal filter extraction
   - Abbreviation expansion
   - Entity extraction
   - Query rewriting
   - Metadata filtering

6. RAG Pipeline (rag_pipeline.py)
   - Complete orchestration
   - Data ingestion
   - Multi-method retrieval
   - Optional LLM integration

Key Features:
=============
✓ Hybrid Retrieval (dense + sparse)
✓ Entity Linking & Knowledge Graphs
✓ Query Understanding
✓ Temporal Filtering
✓ Metadata-based Search
✓ Cross-encoder Reranking
✓ Optional LLM Generation
✓ Production-ready Logging
✓ Comprehensive Error Handling
✓ Flexible Configuration

Quick Start:
============
1. cd csa-rag-system
2. bash setup.sh
3. Place news files in data/raw/
4. python examples/run_demo.py
5. python examples/interactive_cli.py

Configuration:
===============
- config.yaml      : Main settings
- .env             : Environment variables
- requirements.txt : Python dependencies

Documentation:
===============
- README.md         : Full guide (60+ sections)
- QUICKSTART.md     : 5-minute setup
- DEPLOYMENT.md     : Production options
- STATUS.md         : Project overview
- This file         : Structure guide

Support:
========
- See README.md for comprehensive documentation
- Check DEPLOYMENT.md for production setup
- Review STATUS.md for troubleshooting
- Explore notebooks/rag_exploration.ipynb for examples
EOF
