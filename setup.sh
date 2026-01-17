#!/bin/bash
# Setup script for CSA News RAG System

set -e

echo "==========================================="
echo "CSA News RAG System - Setup Script"
echo "==========================================="
echo ""

# Check Python
echo "✓ Checking Python installation..."
python3 --version

# Create virtual environment
echo ""
echo "✓ Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo ""
echo "✓ Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download spaCy model
echo ""
echo "✓ Downloading spaCy model..."
python -m spacy download en_core_web_sm

# Create directories
echo ""
echo "✓ Creating required directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/vector_db
mkdir -p logs
mkdir -p backups

# Setup environment file
echo ""
echo "✓ Setting up environment file..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "  Created .env from template"
    echo "  ⚠️  Please edit .env and add your OpenAI API key if needed"
else
    echo "  .env already exists"
fi

echo ""
echo "==========================================="
echo "✓ Setup Complete!"
echo "==========================================="
echo ""
echo "Next steps:"
echo "1. Place your news files in: data/raw/"
echo "2. Run the demo: python examples/run_demo.py"
echo "3. Or use interactive CLI: python examples/interactive_cli.py"
echo ""
echo "Documentation:"
echo "- Quick Start: cat QUICKSTART.md"
echo "- Full Guide: cat README.md"
echo "- Deployment: cat DEPLOYMENT.md"
echo ""
