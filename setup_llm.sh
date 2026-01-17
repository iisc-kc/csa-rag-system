#!/bin/bash
# Script to install LLM generation dependencies

echo "Installing LLM generation dependencies..."

# Install transformers and accelerate
pip install transformers>=4.35.0 accelerate>=0.24.0

# Optional: Install bitsandbytes for quantization (if not already installed)
pip install bitsandbytes>=0.41.0

echo ""
echo "✅ LLM generation dependencies installed!"
echo ""
echo "Recommended models for H200 GPU:"
echo "  1. meta-llama/Llama-3.1-8B-Instruct (Recommended - Fast, good quality)"
echo "  2. meta-llama/Llama-3.1-70B-Instruct (Best quality, needs more VRAM)"
echo "  3. mistralai/Mistral-7B-Instruct-v0.3 (Faster, good for low latency)"
echo ""
echo "To enable LLM generation:"
echo "  1. Set 'generation.enabled: true' in config.yaml (already done)"
echo "  2. The model will auto-download on first use"
echo "  3. Run: python examples/interactive_cli.py"
echo ""
echo "Model will be cached in ~/.cache/huggingface/"
echo "Llama-3.1-8B requires ~16GB disk space, ~8GB GPU VRAM"
