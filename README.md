# CSA News RAG System - Implementation Guide

## Overview

This is a complete implementation of a Retrieval Augmented Generation (RAG) system for the IISc CSA News webpage. It combines advanced retrieval techniques with entity extraction and optional LLM-based generation to provide accurate, sourced answers about CSA news and achievements.

## Project Structure

```
csa-rag-system/
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration management
│   ├── rag_pipeline.py           # Main RAG pipeline
│   ├── extraction/
│   │   ├── __init__.py          # Data extraction & preprocessing
│   │   └── entity.py            # Entity extraction and linking
│   ├── embeddings/
│   │   └── __init__.py          # Embedding models and vector DB
│   ├── retrieval/
│   │   └── __init__.py          # Retrieval strategies (hybrid, BM25, dense)
│   └── utils/
│       └── __init__.py          # Query enhancement, filtering
├── data/
│   ├── raw/                     # Raw HTML/JSON news files
│   └── processed/               # Processed chunks (JSON)
├── examples/
│   ├── run_demo.py             # Complete demo script
│   └── interactive_cli.py       # Interactive query interface
├── notebooks/                   # Jupyter notebooks for exploration
├── config.yaml                  # Main configuration file
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variables template
└── README.md                    # This file
```

## Key Components

### 1. **Data Extraction & Preprocessing** (`src/extraction/`)

Extracts structured information from news articles:

- **NewsItem**: Data model for a single news item
- **NewsExtractor**: Parses dates, categorizes news, extracts entities
- **DataPreprocessor**: Deduplicates, chunks, and prepares data for embedding

Features:
- Automatic date parsing (multiple formats supported)
- Category classification (awards, promotions, publications, etc.)
- Chunking strategies (news-item level or hybrid)

```python
from src.extraction import NewsExtractor, DataPreprocessor

extractor = NewsExtractor()
news_item = extractor.extract_from_text(
    text="Prof. X won Award Y",
    date="October 2025"
)

preprocessor = DataPreprocessor()
chunks = preprocessor.chunk_news_items([news_item])
```

### 2. **Embeddings & Vector Database** (`src/embeddings/`)

Manages embeddings and vector storage:

- **SentenceTransformerEmbedding**: Uses HuggingFace sentence transformers
- **ChromaVectorDatabase**: Persistent vector storage with metadata
- **VectorDatabaseFactory**: Creates appropriate DB instances

Supported embedding models:
- `all-MiniLM-L6-v2` - Fast, lightweight
- `all-mpnet-base-v2` - Better quality (recommended)
- OpenAI `text-embedding-3-small/large` - Superior performance (requires API key)

```python
from src.embeddings import SentenceTransformerEmbedding, VectorDatabaseFactory

embedding = SentenceTransformerEmbedding("all-mpnet-base-v2")
vector_db = VectorDatabaseFactory.create("chromadb", db_path="./data/vector_db")

# Generate embeddings
embeddings = embedding.embed(texts)
vector_db.add_documents(documents, embeddings)
```

### 3. **Retrieval Strategies** (`src/retrieval/`)

Implements multiple retrieval methods:

#### Dense Retrieval
- Vector similarity search
- Semantic understanding
- Fast inference

#### Sparse Retrieval (BM25)
- Keyword matching
- Exact name matching
- High precision for specific terms

#### Hybrid Retrieval (Recommended)
- Combines dense and sparse methods
- Configurable weights
- Best for academic content

#### Reranking
- Cross-encoder based refinement
- Improves top results
- Optional performance cost

```python
from src.retrieval import DenseRetriever, SparseRetriever, HybridRetriever

dense_retriever = DenseRetriever(embedding_model, vector_db)
sparse_retriever = SparseRetriever(documents)
hybrid = HybridRetriever(dense_retriever, sparse_retriever, 
                         dense_weight=0.6, sparse_weight=0.4)

results = hybrid.retrieve(query, top_k=5)
```

### 4. **Query Enhancement** (`src/utils/`)

Improves query understanding:

- **Temporal Filter Extraction**: Understands "recent", "last year", etc.
- **Abbreviation Expansion**: Converts "Prof." → "Professor"
- **Entity Extraction**: Identifies names, awards, years
- **Query Rewriting**: Generates alternative formulations

```python
from src.utils import QueryEnhancer

enhancer = QueryEnhancer()
enhanced = enhancer.enhance_query("Recent awards")
temporal_filter = enhancer.extract_temporal_filters("awards this year")
entities = enhancer.extract_entities("Prof. Arkaprava Basu")
```

### 5. **Entity Extraction & Linking** (`src/extraction/entity.py`)

Builds a knowledge graph of entities:

- **People**: Professors, students, researchers
- **Awards**: Achievements and recognitions
- **Organizations**: Departments, institutions

Creates relationships:
- Person received Award
- Person affiliated with Organization
- Enables entity-based querying

```python
from src.extraction.entity import EntityGraph

graph = EntityGraph()
graph.build_from_chunks(chunks)

# Search entities
people = graph.search_entities("Arkaprava", entity_type="person")
profile = graph.get_entity_profile("Prof. Arkaprava Basu")
```

### 6. **RAG Pipeline** (`src/rag_pipeline.py`)

Complete end-to-end system:

```python
from src.rag_pipeline import CSANewsRAG

# Initialize
rag = CSANewsRAG(
    embedding_model="all-mpnet-base-v2",
    vector_db_type="chromadb",
    retrieval_method="hybrid",
    use_reranker=True,
    use_entity_graph=True
)

# Ingest data
rag.ingest_data(chunks)

# Query
result = rag.query(
    "Who won awards in 2025?",
    top_k=5,
    use_llm=True  # Optional: use GPT-4 for response generation
)

# Get stats
stats = rag.get_stats()
```

## Configuration

### `config.yaml`

Main configuration file:

```yaml
embeddings:
  model_name: all-mpnet-base-v2
  embedding_dimension: 768

retrieval:
  method: hybrid
  top_k: 20
  dense_weight: 0.6
  sparse_weight: 0.4
  
llm:
  model: gpt-4
  temperature: 0.7
```

### `.env` (Optional)

Environment variables for LLM integration:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4
```

## Getting Started

### Installation

1. **Clone and setup**:
```bash
cd csa-rag-system
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. **Download spaCy model** (for entity extraction):
```bash
python -m spacy download en_core_web_sm
```

### Running the Demo

1. **Prepare data**:
   - Place HTML or JSON files in `data/raw/`
   - Or use the script with example data

2. **Run demo**:
```bash
python examples/run_demo.py
```

This will:
- Load and process news data
- Initialize RAG system
- Ingest data into vector DB
- Run example queries
- Display entity graphs

### Interactive Query Interface

```bash
python examples/interactive_cli.py
```

Commands:
```
query Who won awards?        # Query the system
entity Arkaprava            # Search for entity
profile Prof. Arkaprava     # Get entity profile
stats                       # Show system statistics
help                        # Show help
exit                        # Exit
```

## Advanced Usage

### Custom Embedding Models

```python
from src.embeddings import SentenceTransformerEmbedding

# Using different models
embedding = SentenceTransformerEmbedding("paraphrase-multilingual-MiniLM-L12-v2")  # Multilingual
embedding = SentenceTransformerEmbedding("all-mpnet-base-v2", device="cuda")  # GPU
```

### Metadata Filtering

```python
from src.utils import MetadataFilter

# Filter by category and year
filters = MetadataFilter.create_filter(
    categories=["award", "promotion"],
    years=[2024, 2025],
    people=["Arkaprava Basu"]
)

results = rag.query(query, filters=filters)
```

### LLM Integration

```python
# Requires OpenAI API key in .env
result = rag.query(
    "Who won awards in 2025?",
    use_llm=True  # Generates comprehensive answer using GPT-4
)

print(result['answer'])  # LLM-generated response
print(result['sources']) # Source citations
```

## Evaluation Metrics

The system tracks:

1. **Retrieval Accuracy**: Are relevant documents retrieved?
2. **Answer Correctness**: Is the generated answer factual?
3. **Source Attribution**: Are sources properly cited?
4. **Latency**: Response time < 2-3 seconds
5. **User Feedback**: Thumbs up/down ratings

## Performance Tips

1. **Use GPU**: Set `device="cuda"` for faster embeddings
2. **Batch Processing**: Process documents in batches
3. **Metadata Filtering**: Filter early to reduce search space
4. **Caching**: Cache frequent queries
5. **Reranker**: Use carefully - adds ~100ms per query

## Troubleshooting

### Common Issues

**1. "FAISS support not yet implemented"**
- Use ChromaDB instead (default and recommended)

**2. "OpenAI API key not configured"**
- Create `.env` file with `OPENAI_API_KEY=...`
- Or set environment variable

**3. Slow embeddings**
- Use smaller model: `all-MiniLM-L6-v2`
- Use GPU: `device="cuda"`

**4. Poor retrieval results**
- Check chunk quality
- Increase `top_k` retrieval
- Enable reranking

## Future Enhancements

- [ ] Multi-hop retrieval
- [ ] Answer verification
- [ ] Streaming responses
- [ ] PDF/HTML parsing improvements
- [ ] Web scraping integration
- [ ] Real-time indexing
- [ ] Caching layer
- [ ] API server (FastAPI)

## References

- Claude Sonnet 4.5 recommendations: RAG strategy document
- LangChain: https://python.langchain.com
- ChromaDB: https://docs.trychroma.com
- Sentence Transformers: https://www.sbert.net
- OpenAI API: https://platform.openai.com

## License

This project is part of IISc CSA department research.

## Support

For issues or questions, contact the CSA department IT team.
