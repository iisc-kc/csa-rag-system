#!/bin/bash
# Quick test without heavy installations

echo "=================================================="
echo "CSA RAG System - Quick Status Check"
echo "=================================================="
echo ""

# Show current state
echo "📄 PDFs in data/raw/:"
ls -1 data/raw/*.pdf 2>/dev/null | wc -l

echo ""
echo "📊 Current chunks.json:"
if [ -f "data/processed/chunks.json" ]; then
    CHUNK_COUNT=$(python3 -c "import json; print(len(json.load(open('data/processed/chunks.json'))))" 2>/dev/null || echo "unknown")
    echo "  Total chunks: $CHUNK_COUNT"
    
    echo ""
    echo "📄 PDFs in chunks:"
    python3 -c "
import json
try:
    chunks = json.load(open('data/processed/chunks.json'))
    pdfs = set(c['metadata']['source_url'] for c in chunks if 'metadata' in c and 'source_url' in c['metadata'])
    print(f'  Total unique PDFs: {len(pdfs)}')
    for pdf in sorted(pdfs):
        print(f'  ✓ {pdf}')
    
    # Check if news_4.pdf is missing
    if 'news_4.pdf' not in pdfs:
        print('')
        print('  ❌ news_4.pdf is MISSING (this is the bug!)')
    else:
        print('')
        print('  ✓ news_4.pdf is present')
except Exception as e:
    print(f'  Error: {e}')
"
else
    echo "  No chunks.json found"
fi

echo ""
echo "=================================================="
echo "📦 Package Status:"
echo "=================================================="

# Check each package
python3 -c "import sentence_transformers" 2>/dev/null && echo "✓ sentence-transformers" || echo "❌ sentence-transformers (needed)"
python3 -c "import chromadb" 2>/dev/null && echo "✓ chromadb" || echo "❌ chromadb (needed)"
python3 -c "import PyPDF2" 2>/dev/null && echo "✓ PyPDF2" || echo "❌ PyPDF2 (needed)"
python3 -c "import pdfplumber" 2>/dev/null && echo "✓ pdfplumber" || echo "❌ pdfplumber (needed)"
python3 -c "import spacy" 2>/dev/null && echo "✓ spacy" || echo "❌ spacy (needed)"

echo ""
echo "=================================================="
echo "Next Steps:"
echo "=================================================="
echo ""
echo "If packages are missing, install with:"
echo "  pip install sentence-transformers chromadb PyPDF2 pdfplumber spacy"
echo ""
echo "Then run:"
echo "  python3 reprocess_improved.py"
echo ""
echo "This will:"
echo "  • Fix the news_4.pdf missing issue"
echo "  • Use better embedding model (BGE-large)"
echo "  • Enable reranker for better quality"
echo "=================================================="
