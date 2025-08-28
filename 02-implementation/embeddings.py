"""
Embedding generation utilities for RAG implementation
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional, Union
import time
import hashlib
import json
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class EmbeddingGenerator:
    """
    Base class for embedding generation
    """
    
    def __init__(self, model_name: str, dimension: int, batch_size: int = 32):
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.cache = {}  # Simple in-memory cache
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        raise NotImplementedError
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.generate_embeddings([text])[0]
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.md5(text.encode()).hexdigest()
    
    def _batch_process(self, texts: List[str]) -> List[np.ndarray]:
        """Process texts in batches"""
        embeddings = []
        
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_embeddings = self._process_batch(batch)
            embeddings.extend(batch_embeddings)
        
        return embeddings
    
    def _process_batch(self, batch: List[str]) -> List[np.ndarray]:
        """Process a single batch of texts"""
        raise NotImplementedError


class SentenceTransformerEmbedding(EmbeddingGenerator):
    """
    Sentence Transformers embedding generator
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers package required")
        
        # Load model
        self.model = SentenceTransformer(model_name)
        dimension = self.model.get_sentence_embedding_dimension()
        
        super().__init__(model_name, dimension, batch_size)
        
        # Set device
        if TORCH_AVAILABLE and torch.cuda.is_available():
            self.model = self.model.to('cuda')
            print(f"🚀 Using GPU for embeddings")
        else:
            print(f"💻 Using CPU for embeddings")
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using sentence transformers"""
        if not texts:
            return np.array([])
        
        # Check cache first
        cached_embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self.cache:
                cached_embeddings.append((i, self.cache[cache_key]))
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Generate embeddings for uncached texts
        if uncached_texts:
            print(f"🔄 Generating {len(uncached_texts)} new embeddings...")
            start_time = time.time()
            
            new_embeddings = self.model.encode(
                uncached_texts,
                batch_size=self.batch_size,
                show_progress_bar=len(uncached_texts) > 10,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            # Cache new embeddings
            for i, text in enumerate(uncached_texts):
                cache_key = self._get_cache_key(text)
                self.cache[cache_key] = new_embeddings[i]
            
            end_time = time.time()
            print(f"✅ Generated embeddings in {end_time - start_time:.2f}s")
        
        # Combine cached and new embeddings
        all_embeddings = [None] * len(texts)
        
        # Place cached embeddings
        for idx, embedding in cached_embeddings:
            all_embeddings[idx] = embedding
        
        # Place new embeddings
        if uncached_texts:
            for i, idx in enumerate(uncached_indices):
                cache_key = self._get_cache_key(texts[idx])
                all_embeddings[idx] = self.cache[cache_key]
        
        return np.array(all_embeddings)


class OpenAIEmbedding(EmbeddingGenerator):
    """
    OpenAI embedding generator
    """
    
    def __init__(self, model_name: str = "text-embedding-ada-002", batch_size: int = 100):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required")
        
        # Set API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable required")
        
        openai.api_key = api_key
        
        # Model dimensions
        model_dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
        }
        
        dimension = model_dimensions.get(model_name, 1536)
        super().__init__(model_name, dimension, batch_size)
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API"""
        if not texts:
            return np.array([])
        
        # Check cache first
        cached_embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self.cache:
                cached_embeddings.append((i, self.cache[cache_key]))
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Generate embeddings for uncached texts
        new_embeddings = []
        if uncached_texts:
            print(f"🔄 Generating {len(uncached_texts)} OpenAI embeddings...")
            start_time = time.time()
            
            # Process in batches to respect API limits
            for i in range(0, len(uncached_texts), self.batch_size):
                batch = uncached_texts[i:i + self.batch_size]
                
                try:
                    response = openai.embeddings.create(
                        model=self.model_name,
                        input=batch
                    )
                    
                    batch_embeddings = [item.embedding for item in response.data]
                    new_embeddings.extend(batch_embeddings)
                    
                    # Rate limiting
                    time.sleep(0.1)
                    
                except Exception as e:
                    print(f"❌ Error generating embeddings: {e}")
                    raise
            
            # Cache new embeddings
            for i, text in enumerate(uncached_texts):
                cache_key = self._get_cache_key(text)
                self.cache[cache_key] = np.array(new_embeddings[i])
            
            end_time = time.time()
            print(f"✅ Generated embeddings in {end_time - start_time:.2f}s")
        
        # Combine cached and new embeddings
        all_embeddings = [None] * len(texts)
        
        # Place cached embeddings
        for idx, embedding in cached_embeddings:
            all_embeddings[idx] = embedding
        
        # Place new embeddings
        if uncached_texts:
            for i, idx in enumerate(uncached_indices):
                cache_key = self._get_cache_key(texts[idx])
                all_embeddings[idx] = self.cache[cache_key]
        
        return np.array(all_embeddings)


class EmbeddingManager:
    """
    High-level embedding management with persistence
    """
    
    def __init__(self, generator: EmbeddingGenerator, cache_dir: Optional[str] = None):
        self.generator = generator
        self.cache_dir = Path(cache_dir) if cache_dir else Path("./embedding_cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        # Load persistent cache
        self._load_cache()
    
    def generate_embeddings(self, texts: List[str], save_cache: bool = True) -> np.ndarray:
        """Generate embeddings with persistent caching"""
        embeddings = self.generator.generate_embeddings(texts)
        
        if save_cache:
            self._save_cache()
        
        return embeddings
    
    def generate_chunk_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate embeddings for document chunks"""
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.generate_embeddings(texts)
        
        # Add embeddings to chunks
        enriched_chunks = []
        for i, chunk in enumerate(chunks):
            enriched_chunk = chunk.copy()
            enriched_chunk["embedding"] = embeddings[i]
            enriched_chunk["embedding_model"] = self.generator.model_name
            enriched_chunks.append(enriched_chunk)
        
        return enriched_chunks
    
    def _load_cache(self):
        """Load persistent cache from disk"""
        cache_file = self.cache_dir / f"{self.generator.model_name.replace('/', '_')}_cache.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    cache_data = json.load(f)
                
                # Convert lists back to numpy arrays
                for key, value in cache_data.items():
                    self.generator.cache[key] = np.array(value)
                
                print(f"📂 Loaded {len(cache_data)} cached embeddings")
            except Exception as e:
                print(f"⚠️  Warning: Could not load cache: {e}")
    
    def _save_cache(self):
        """Save persistent cache to disk"""
        cache_file = self.cache_dir / f"{self.generator.model_name.replace('/', '_')}_cache.json"
        
        try:
            # Convert numpy arrays to lists for JSON serialization
            cache_data = {}
            for key, value in self.generator.cache.items():
                if isinstance(value, np.ndarray):
                    cache_data[key] = value.tolist()
                else:
                    cache_data[key] = value
            
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f)
            
        except Exception as e:
            print(f"⚠️  Warning: Could not save cache: {e}")
    
    def clear_cache(self):
        """Clear both memory and disk cache"""
        self.generator.cache.clear()
        
        cache_file = self.cache_dir / f"{self.generator.model_name.replace('/', '_')}_cache.json"
        if cache_file.exists():
            cache_file.unlink()
        
        print("🗑️  Cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "cached_embeddings": len(self.generator.cache),
            "model_name": self.generator.model_name,
            "dimension": self.generator.dimension,
            "cache_dir": str(self.cache_dir)
        }


def create_embedding_manager(model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                           cache_dir: Optional[str] = None) -> EmbeddingManager:
    """Create an embedding manager with the specified model"""
    
    if model_name.startswith("text-embedding"):
        # OpenAI model
        generator = OpenAIEmbedding(model_name)
    else:
        # Sentence Transformers model
        generator = SentenceTransformerEmbedding(model_name)
    
    return EmbeddingManager(generator, cache_dir)


def compare_embeddings(text1: str, text2: str, model_names: List[str]) -> Dict[str, float]:
    """Compare similarity between two texts using different embedding models"""
    results = {}
    
    for model_name in model_names:
        try:
            manager = create_embedding_manager(model_name)
            embeddings = manager.generate_embeddings([text1, text2])
            
            # Calculate cosine similarity
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            results[model_name] = float(similarity)
            
        except Exception as e:
            print(f"❌ Error with model {model_name}: {e}")
            results[model_name] = None
    
    return results


if __name__ == "__main__":
    # Demo embedding generation
    print("🔢 Embedding Generation Demo\n")
    
    # Sample texts
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "A fast brown fox leaps over a sleepy dog",
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with multiple layers",
        "Python is a popular programming language"
    ]
    
    # Test with sentence transformers (if available)
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        print("🤖 Testing Sentence Transformers:")
        manager = create_embedding_manager("sentence-transformers/all-MiniLM-L6-v2")
        embeddings = manager.generate_embeddings(texts)
        
        print(f"  Generated {len(embeddings)} embeddings")
        print(f"  Embedding dimension: {embeddings.shape[1]}")
        
        # Show similarity between first two texts
        similarity = np.dot(embeddings[0], embeddings[1])
        print(f"  Similarity between first two texts: {similarity:.4f}")
        
        print(f"  Cache stats: {manager.get_cache_stats()}")
    
    # Compare models
    print(f"\n📊 Model Comparison:")
    model_names = ["sentence-transformers/all-MiniLM-L6-v2"]
    if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        model_names.append("text-embedding-ada-002")
    
    similarities = compare_embeddings(texts[0], texts[1], model_names)
    
    for model, similarity in similarities.items():
        if similarity is not None:
            print(f"  {model}: {similarity:.4f}")
        else:
            print(f"  {model}: Error")
    
    print(f"\n✅ Embedding demo complete!")
    print(f"💡 Tip: Use different models for different use cases - local models for privacy, OpenAI for quality")
