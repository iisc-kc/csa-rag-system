# Deployment Guide for CSA News RAG System

## Overview

This guide explains how to deploy the RAG system in production environments.

## Option 1: Command-Line Interface (Simplest)

```bash
# Setup
cd csa-rag-system
pip install -r requirements.txt

# Prepare data
# Place news HTML/JSON files in data/raw/

# Run demo (one-time setup)
python examples/run_demo.py

# Run interactive interface
python examples/interactive_cli.py
```

**Pros**: Simple, no infrastructure needed  
**Cons**: Single user, no remote access

## Option 2: FastAPI Web Server (Recommended)

Create `src/api.py`:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.rag_pipeline import CSANewsRAG

app = FastAPI(title="CSA News RAG API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = None

@app.on_event("startup")
async def startup():
    global rag
    rag = CSANewsRAG()
    # Load data
    from src.extraction import DataPreprocessor
    preprocessor = DataPreprocessor()
    chunks = preprocessor.load_chunks("data/processed/chunks.json")
    rag.ingest_data(chunks)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = False

@app.post("/query")
async def query(request: QueryRequest):
    result = rag.query(
        request.query,
        top_k=request.top_k,
        use_llm=request.use_llm
    )
    return result

@app.get("/entity/{entity_name}")
async def get_entity(entity_name: str):
    profile = rag.get_entity_profile(entity_name)
    return profile or {"error": "Entity not found"}

@app.get("/stats")
async def get_stats():
    return rag.get_stats()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

Run with:
```bash
pip install fastapi uvicorn
python -m uvicorn src.api:app --reload
```

API endpoints:
- `POST /query` - Query the RAG system
- `GET /entity/{name}` - Get entity profile
- `GET /stats` - System statistics

## Option 3: Docker Container

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download models
RUN python -m spacy download en_core_web_sm

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  rag-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    restart: unless-stopped
```

Deploy:
```bash
docker-compose up -d
```

## Option 4: Cloud Deployment

### AWS Lambda

```python
# src/handler.py
from src.rag_pipeline import CSANewsRAG
import json

rag = None

def lambda_handler(event, context):
    global rag
    
    if rag is None:
        from src.extraction import DataPreprocessor
        rag = CSANewsRAG()
        preprocessor = DataPreprocessor()
        chunks = preprocessor.load_chunks("data/processed/chunks.json")
        rag.ingest_data(chunks)
    
    body = json.loads(event['body'])
    query = body['query']
    
    result = rag.query(query, top_k=5, use_llm=False)
    
    return {
        'statusCode': 200,
        'body': json.dumps(result, default=str)
    }
```

### Google Cloud Run

```bash
gcloud run deploy csa-rag \
  --source . \
  --platform managed \
  --region us-central1
```

### Hugging Face Spaces

```bash
# Create requirements.txt
# Create app.py with Gradio interface
# Push to repo: huggingface.com/spaces
```

## Data Management

### Loading News Data

```python
# From HTML files
from bs4 import BeautifulSoup

def load_html(filepath):
    with open(filepath, 'r') as f:
        soup = BeautifulSoup(f, 'html.parser')
        # Extract news items
        return extract_news(soup)

# From JSON
import json

def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

# From web scraping
import requests

def scrape_website(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    return extract_news(soup)
```

### Database Backup

```bash
# Backup ChromaDB
tar -czf vector_db_backup.tar.gz data/vector_db/

# Backup processed chunks
cp data/processed/chunks.json backups/chunks_$(date +%Y%m%d).json
```

## Monitoring

### Performance Metrics

Track in production:
- Query latency (target: <500ms)
- Retrieval accuracy
- User satisfaction
- Error rates

### Logging

```python
from loguru import logger

logger.add(
    "logs/rag_production.log",
    rotation="100 MB",
    retention="30 days",
    level="INFO"
)
```

### Alerting

Set up alerts for:
- High latency (>1s)
- Retrieval failures
- Entity graph errors

## Security

1. **API Authentication**
   ```python
   from fastapi.security import HTTPBearer
   security = HTTPBearer()
   ```

2. **Rate Limiting**
   ```python
   from slowapi import Limiter
   limiter = Limiter(key_func=get_remote_address)
   ```

3. **Input Validation**
   ```python
   from pydantic import BaseModel, validator
   ```

4. **HTTPS**
   - Use Let's Encrypt SSL certificates
   - Enable CORS carefully

## Performance Optimization

### Caching

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_query(query):
    return rag.query(query)
```

### Batching

```python
def batch_queries(queries):
    results = []
    for query in queries:
        results.append(rag.query(query))
    return results
```

### Model Optimization

```python
# Quantization
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

# ONNX export for speed
```

## Maintenance

### Regular Updates

```bash
# Weekly: Update vector DB with new news
python examples/run_demo.py

# Monthly: Review logs and metrics
tail -100 logs/rag_production.log

# Quarterly: Evaluate model performance
python scripts/evaluate.py
```

### Testing

```bash
# Unit tests
pytest tests/

# Integration tests
pytest tests/integration/

# Performance tests
pytest tests/performance/ -v
```

## Troubleshooting

### High Memory Usage
- Use smaller embedding model
- Implement pagination for results
- Clear cache periodically

### Slow Responses
- Enable reranker caching
- Use faster model
- Add result caching

### Accuracy Issues
- Retrain entity extraction
- Adjust hybrid retrieval weights
- Fine-tune prompts (for LLM)

## Support

For issues:
1. Check logs: `tail logs/rag_production.log`
2. Review configuration: `cat config.yaml`
3. Test components individually
4. Contact IISc CSA IT team
