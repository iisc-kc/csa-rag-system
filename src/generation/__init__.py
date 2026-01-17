"""
Answer generation module using LLMs for RAG system.
Supports multiple LLM backends: Llama, Mistral, Qwen, GPT-4, etc.
"""

import os
import logging
from typing import List, Dict, Optional
import torch

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Generate natural language answers from retrieved context using LLMs."""
    
    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B-Instruct", 
                 temperature: float = 0.3,
                 max_new_tokens: int = 512,
                 device: str = "auto"):
        """
        Initialize the answer generator.
        
        Args:
            model_name: HuggingFace model name or path
            temperature: Sampling temperature (0.0-1.0, lower = more deterministic)
            max_new_tokens: Maximum tokens to generate
            device: Device to run on ("auto", "cuda", "cpu")
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        
        # Auto-detect device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Initializing LLM: {model_name} on {self.device}")
        
        # Check if using API-based model
        if "gpt-4" in model_name.lower() or "gpt-3.5" in model_name.lower():
            self._init_openai()
        else:
            self._init_local_model()
    
    def _init_openai(self):
        """Initialize OpenAI API client."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.backend = "openai"
            logger.info("Using OpenAI API backend")
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OpenAI: {e}")
    
    def _init_local_model(self):
        """Initialize local HuggingFace model."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            
            logger.info(f"Loading tokenizer: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            logger.info(f"Loading model: {self.model_name}")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                low_cpu_mem_usage=True
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            # Create pipeline for easier generation
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            self.backend = "local"
            logger.info(f"Model loaded successfully on {self.device}")
            
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers accelerate")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
    
    def _build_prompt(self, query: str, context_docs: List[Dict], 
                     include_citations: bool = True) -> str:
        """
        Build the prompt for the LLM with query and retrieved context.
        
        Args:
            query: User's query
            context_docs: List of retrieved documents with metadata
            include_citations: Whether to ask for citations
        
        Returns:
            Formatted prompt string
        """
        # Format context with citations
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            content = doc.get('content', doc.get('document', ''))
            metadata = doc.get('metadata', {})
            date = metadata.get('date', 'Unknown date')
            category = metadata.get('category', 'general')
            
            context_parts.append(f"[{i}] ({date} - {category.upper()})\n{content}\n")
        
        context_text = "\n".join(context_parts)
        
        # Build system message
        system_msg = """You are an expert assistant answering questions about IISc CSA (Computer Science and Automation) department news, including faculty appointments, awards, publications, promotions, and departmental activities.

Your task:
1. Answer the user's question based ONLY on the provided context
2. Be concise, accurate, and factual
3. Cite sources using [1], [2], etc. when making claims
4. If the answer is not in the context, say "I don't have enough information to answer this question."
5. Do not make up or infer information not present in the context
6. For date-related queries, provide specific dates when available
"""

        if include_citations:
            system_msg += "7. Always include citation numbers [1], [2], etc. after statements\n"
        
        # Build user message
        user_msg = f"""Context documents:

{context_text}

Question: {query}

Answer:"""
        
        return system_msg, user_msg
    
    def generate(self, query: str, context_docs: List[Dict], 
                include_citations: bool = True) -> Dict:
        """
        Generate an answer based on query and retrieved context.
        
        Args:
            query: User's query
            context_docs: List of retrieved documents
            include_citations: Whether to include citations
        
        Returns:
            Dict with 'answer', 'citations', 'model'
        """
        if not context_docs:
            return {
                'answer': "I don't have any relevant information to answer this question.",
                'citations': [],
                'model': self.model_name
            }
        
        system_msg, user_msg = self._build_prompt(query, context_docs, include_citations)
        
        try:
            if self.backend == "openai":
                answer = self._generate_openai(system_msg, user_msg)
            else:
                answer = self._generate_local(system_msg, user_msg)
            
            # Extract citations from answer
            import re
            citation_pattern = r'\[(\d+)\]'
            cited_nums = list(set(re.findall(citation_pattern, answer)))
            cited_nums.sort(key=int)
            
            citations = []
            for num in cited_nums:
                idx = int(num) - 1
                if 0 <= idx < len(context_docs):
                    doc = context_docs[idx]
                    citations.append({
                        'number': num,
                        'content': doc.get('content', doc.get('document', ''))[:200] + '...',
                        'metadata': doc.get('metadata', {})
                    })
            
            return {
                'answer': answer.strip(),
                'citations': citations,
                'model': self.model_name
            }
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return {
                'answer': f"Error generating answer: {str(e)}",
                'citations': [],
                'model': self.model_name
            }
    
    def _generate_openai(self, system_msg: str, user_msg: str) -> str:
        """Generate using OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens
        )
        return response.choices[0].message.content
    
    def _generate_local(self, system_msg: str, user_msg: str) -> str:
        """Generate using local HuggingFace model."""
        # Format for Llama/Mistral chat template
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]
        
        # Apply chat template if available
        if hasattr(self.tokenizer, 'apply_chat_template'):
            prompt = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        else:
            # Fallback: simple concatenation
            prompt = f"{system_msg}\n\n{user_msg}"
        
        # Generate
        outputs = self.pipeline(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=True if self.temperature > 0 else False,
            top_p=0.95,
            repetition_penalty=1.1,
            return_full_text=False
        )
        
        return outputs[0]['generated_text']
    
    def __repr__(self):
        return f"AnswerGenerator(model={self.model_name}, backend={self.backend}, device={self.device})"


# Recommended models for different use cases
RECOMMENDED_MODELS = {
    "fast": "mistralai/Mistral-7B-Instruct-v0.3",  # Fast, efficient
    "balanced": "meta-llama/Llama-3.1-8B-Instruct",  # Good quality/speed balance
    "quality": "meta-llama/Llama-3.1-70B-Instruct",  # High quality (needs more VRAM)
    "small": "microsoft/Phi-3-mini-4k-instruct",  # Smallest, for CPU
    "api": "gpt-4-turbo",  # Best quality via API
}


def get_recommended_model(preference: str = "balanced") -> str:
    """
    Get recommended model based on preference.
    
    Args:
        preference: One of "fast", "balanced", "quality", "small", "api"
    
    Returns:
        Model name string
    """
    return RECOMMENDED_MODELS.get(preference, RECOMMENDED_MODELS["balanced"])
