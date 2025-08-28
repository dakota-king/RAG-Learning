"""
Configuration settings for RAG implementation
"""

import os
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models"""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    batch_size: int = 32
    normalize: bool = True


@dataclass
class ChunkingConfig:
    """Configuration for document chunking"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    separator: str = "\n\n"
    length_function: str = "len"  # "len" or "tiktoken"


@dataclass
class VectorStoreConfig:
    """Configuration for vector database"""
    collection_name: str = "rag_documents"
    persist_directory: str = "./chroma_db"
    similarity_metric: str = "cosine"  # "cosine", "euclidean", "dot_product"


@dataclass
class RetrievalConfig:
    """Configuration for retrieval"""
    top_k: int = 5
    similarity_threshold: float = 0.0
    max_context_length: int = 4000
    rerank: bool = False


@dataclass
class GenerationConfig:
    """Configuration for text generation"""
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.1
    max_tokens: int = 500
    system_prompt: str = """You are a helpful assistant that answers questions based on the provided context. 
Only use information from the context to answer questions. If the context doesn't contain enough information 
to answer the question, say so clearly."""


class RAGConfig:
    """Main configuration class for RAG system"""
    
    def __init__(self):
        self.embedding = EmbeddingConfig()
        self.chunking = ChunkingConfig()
        self.vector_store = VectorStoreConfig()
        self.retrieval = RetrievalConfig()
        self.generation = GenerationConfig()
        
        # API Keys
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        
        # Validate required settings
        self._validate_config()
    
    def _validate_config(self):
        """Validate configuration settings"""
        if not self.openai_api_key and "gpt" in self.generation.model_name.lower():
            print("⚠️  Warning: OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        if self.chunking.chunk_overlap >= self.chunking.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        
        if self.retrieval.top_k <= 0:
            raise ValueError("top_k must be positive")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            "embedding": {
                "model_name": self.embedding.model_name,
                "dimension": self.embedding.dimension,
                "batch_size": self.embedding.batch_size,
                "normalize": self.embedding.normalize,
            },
            "chunking": {
                "chunk_size": self.chunking.chunk_size,
                "chunk_overlap": self.chunking.chunk_overlap,
                "separator": self.chunking.separator,
                "length_function": self.chunking.length_function,
            },
            "vector_store": {
                "collection_name": self.vector_store.collection_name,
                "persist_directory": self.vector_store.persist_directory,
                "similarity_metric": self.vector_store.similarity_metric,
            },
            "retrieval": {
                "top_k": self.retrieval.top_k,
                "similarity_threshold": self.retrieval.similarity_threshold,
                "max_context_length": self.retrieval.max_context_length,
                "rerank": self.retrieval.rerank,
            },
            "generation": {
                "model_name": self.generation.model_name,
                "temperature": self.generation.temperature,
                "max_tokens": self.generation.max_tokens,
                "system_prompt": self.generation.system_prompt,
            }
        }
    
    def update_from_dict(self, config_dict: Dict[str, Any]):
        """Update config from dictionary"""
        if "embedding" in config_dict:
            for key, value in config_dict["embedding"].items():
                if hasattr(self.embedding, key):
                    setattr(self.embedding, key, value)
        
        if "chunking" in config_dict:
            for key, value in config_dict["chunking"].items():
                if hasattr(self.chunking, key):
                    setattr(self.chunking, key, value)
        
        if "vector_store" in config_dict:
            for key, value in config_dict["vector_store"].items():
                if hasattr(self.vector_store, key):
                    setattr(self.vector_store, key, value)
        
        if "retrieval" in config_dict:
            for key, value in config_dict["retrieval"].items():
                if hasattr(self.retrieval, key):
                    setattr(self.retrieval, key, value)
        
        if "generation" in config_dict:
            for key, value in config_dict["generation"].items():
                if hasattr(self.generation, key):
                    setattr(self.generation, key, value)


# Predefined configurations for different use cases
CONFIGS = {
    "default": RAGConfig(),
    
    "fast": RAGConfig(),
    
    "accurate": RAGConfig(),
    
    "local": RAGConfig(),
}

# Update fast config
CONFIGS["fast"].embedding.model_name = "sentence-transformers/all-MiniLM-L6-v2"
CONFIGS["fast"].chunking.chunk_size = 300
CONFIGS["fast"].retrieval.top_k = 3
CONFIGS["fast"].generation.max_tokens = 300

# Update accurate config
CONFIGS["accurate"].embedding.model_name = "text-embedding-ada-002"
CONFIGS["accurate"].chunking.chunk_size = 800
CONFIGS["accurate"].chunking.chunk_overlap = 100
CONFIGS["accurate"].retrieval.top_k = 7
CONFIGS["accurate"].retrieval.rerank = True
CONFIGS["accurate"].generation.model_name = "gpt-4"

# Update local config (no API keys required)
CONFIGS["local"].embedding.model_name = "sentence-transformers/all-MiniLM-L6-v2"
CONFIGS["local"].generation.model_name = "local"  # Would need local LLM setup


def get_config(config_name: str = "default") -> RAGConfig:
    """Get a predefined configuration"""
    if config_name not in CONFIGS:
        available = ", ".join(CONFIGS.keys())
        raise ValueError(f"Unknown config '{config_name}'. Available: {available}")
    
    return CONFIGS[config_name]


def print_config(config: RAGConfig):
    """Print configuration in a readable format"""
    print("🔧 RAG Configuration:")
    print("=" * 40)
    
    print(f"📊 Embedding:")
    print(f"  Model: {config.embedding.model_name}")
    print(f"  Dimension: {config.embedding.dimension}")
    print(f"  Batch Size: {config.embedding.batch_size}")
    
    print(f"\n📄 Chunking:")
    print(f"  Chunk Size: {config.chunking.chunk_size}")
    print(f"  Overlap: {config.chunking.chunk_overlap}")
    
    print(f"\n🗄️  Vector Store:")
    print(f"  Collection: {config.vector_store.collection_name}")
    print(f"  Metric: {config.vector_store.similarity_metric}")
    
    print(f"\n🔍 Retrieval:")
    print(f"  Top-K: {config.retrieval.top_k}")
    print(f"  Threshold: {config.retrieval.similarity_threshold}")
    
    print(f"\n🤖 Generation:")
    print(f"  Model: {config.generation.model_name}")
    print(f"  Temperature: {config.generation.temperature}")
    print(f"  Max Tokens: {config.generation.max_tokens}")
    
    print("=" * 40)


if __name__ == "__main__":
    # Demo different configurations
    print("Available RAG Configurations:\n")
    
    for name, config in CONFIGS.items():
        print(f"📋 {name.upper()} Configuration:")
        print_config(config)
        print("\n" + "-" * 50 + "\n")
