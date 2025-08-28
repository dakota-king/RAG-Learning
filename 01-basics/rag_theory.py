"""
RAG Theory: Core concepts and mathematical foundations
"""

import numpy as np
from typing import List, Dict, Tuple
import math


class RAGConcepts:
    """
    Theoretical foundations of RAG systems
    """
    
    def __init__(self):
        self.embedding_dim = 384  # Common embedding dimension
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors
        
        Formula: cos(θ) = (A · B) / (||A|| × ||B||)
        """
        dot_product = np.dot(vec1, vec2)
        magnitude_a = np.linalg.norm(vec1)
        magnitude_b = np.linalg.norm(vec2)
        
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0
            
        return dot_product / (magnitude_a * magnitude_b)
    
    def euclidean_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two vectors
        
        Formula: d = √(Σ(ai - bi)²)
        """
        return np.linalg.norm(vec1 - vec2)
    
    def dot_product_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate dot product similarity
        """
        return np.dot(vec1, vec2)
    
    def demonstrate_similarity_metrics(self):
        """
        Demonstrate different similarity metrics with example vectors
        """
        print("=== RAG Similarity Metrics Demo ===\n")
        
        # Example vectors representing different text embeddings
        query_vec = np.array([0.1, 0.8, 0.3, 0.5])
        doc1_vec = np.array([0.2, 0.7, 0.4, 0.6])  # Similar document
        doc2_vec = np.array([0.9, 0.1, 0.1, 0.2])  # Different document
        
        print("Query vector:", query_vec)
        print("Document 1 (similar):", doc1_vec)
        print("Document 2 (different):", doc2_vec)
        print()
        
        # Calculate similarities
        cos_sim_1 = self.cosine_similarity(query_vec, doc1_vec)
        cos_sim_2 = self.cosine_similarity(query_vec, doc2_vec)
        
        eucl_dist_1 = self.euclidean_distance(query_vec, doc1_vec)
        eucl_dist_2 = self.euclidean_distance(query_vec, doc2_vec)
        
        dot_sim_1 = self.dot_product_similarity(query_vec, doc1_vec)
        dot_sim_2 = self.dot_product_similarity(query_vec, doc2_vec)
        
        print("Cosine Similarity:")
        print(f"  Query ↔ Doc1: {cos_sim_1:.4f}")
        print(f"  Query ↔ Doc2: {cos_sim_2:.4f}")
        print()
        
        print("Euclidean Distance (lower = more similar):")
        print(f"  Query ↔ Doc1: {eucl_dist_1:.4f}")
        print(f"  Query ↔ Doc2: {eucl_dist_2:.4f}")
        print()
        
        print("Dot Product Similarity:")
        print(f"  Query ↔ Doc1: {dot_sim_1:.4f}")
        print(f"  Query ↔ Doc2: {dot_sim_2:.4f}")
        print()


class ChunkingStrategies:
    """
    Different approaches to document chunking
    """
    
    @staticmethod
    def fixed_size_chunking(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into fixed-size chunks with overlap
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # Ensure we don't cut words in half
            if end < len(text) and not text[end].isspace():
                last_space = chunk.rfind(' ')
                if last_space > 0:
                    chunk = chunk[:last_space]
                    end = start + last_space
            
            chunks.append(chunk.strip())
            start = end - overlap
            
        return [chunk for chunk in chunks if chunk]
    
    @staticmethod
    def sentence_chunking(text: str, max_sentences: int = 3) -> List[str]:
        """
        Split text into chunks based on sentences
        """
        import re
        
        # Simple sentence splitting (can be improved with spaCy/NLTK)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        
        for sentence in sentences:
            current_chunk.append(sentence)
            
            if len(current_chunk) >= max_sentences:
                chunks.append('. '.join(current_chunk) + '.')
                current_chunk = []
        
        if current_chunk:
            chunks.append('. '.join(current_chunk) + '.')
            
        return chunks
    
    @staticmethod
    def semantic_chunking(text: str, similarity_threshold: float = 0.7) -> List[str]:
        """
        Split text based on semantic similarity (simplified version)
        Note: In practice, this would use actual embeddings
        """
        # This is a simplified demonstration
        # Real implementation would use sentence embeddings
        sentences = text.split('.')
        chunks = []
        current_chunk = [sentences[0]] if sentences else []
        
        for i in range(1, len(sentences)):
            # Simplified semantic similarity (would use actual embeddings)
            # For demo purposes, we'll use a simple heuristic
            current_sent = sentences[i].strip()
            if not current_sent:
                continue
                
            # Simple heuristic: if sentences share common words, they're similar
            current_words = set(current_sent.lower().split())
            chunk_words = set(' '.join(current_chunk).lower().split())
            
            if current_words and chunk_words:
                overlap = len(current_words.intersection(chunk_words))
                similarity = overlap / len(current_words.union(chunk_words))
                
                if similarity >= similarity_threshold:
                    current_chunk.append(current_sent)
                else:
                    if current_chunk:
                        chunks.append('. '.join(current_chunk) + '.')
                    current_chunk = [current_sent]
            else:
                current_chunk.append(current_sent)
        
        if current_chunk:
            chunks.append('. '.join(current_chunk) + '.')
            
        return [chunk for chunk in chunks if chunk.strip()]


class RetrievalStrategies:
    """
    Different retrieval approaches for RAG systems
    """
    
    @staticmethod
    def top_k_retrieval(similarities: List[float], k: int = 3) -> List[int]:
        """
        Retrieve top-k most similar documents
        """
        indexed_similarities = [(i, sim) for i, sim in enumerate(similarities)]
        sorted_similarities = sorted(indexed_similarities, key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in sorted_similarities[:k]]
    
    @staticmethod
    def threshold_retrieval(similarities: List[float], threshold: float = 0.7) -> List[int]:
        """
        Retrieve documents above similarity threshold
        """
        return [i for i, sim in enumerate(similarities) if sim >= threshold]
    
    @staticmethod
    def mmr_retrieval(query_similarities: List[float], 
                     doc_similarities: List[List[float]], 
                     k: int = 3, 
                     lambda_param: float = 0.7) -> List[int]:
        """
        Maximum Marginal Relevance (MMR) for diverse retrieval
        
        MMR = λ * Sim(q,d) - (1-λ) * max(Sim(d,d_selected))
        """
        selected = []
        candidates = list(range(len(query_similarities)))
        
        while len(selected) < k and candidates:
            mmr_scores = []
            
            for i in candidates:
                # Relevance score
                relevance = query_similarities[i]
                
                # Diversity penalty
                if selected:
                    max_similarity = max(doc_similarities[i][j] for j in selected)
                    diversity_penalty = (1 - lambda_param) * max_similarity
                else:
                    diversity_penalty = 0
                
                mmr_score = lambda_param * relevance - diversity_penalty
                mmr_scores.append((i, mmr_score))
            
            # Select document with highest MMR score
            best_doc = max(mmr_scores, key=lambda x: x[1])[0]
            selected.append(best_doc)
            candidates.remove(best_doc)
        
        return selected


def demonstrate_rag_concepts():
    """
    Demonstrate core RAG concepts with examples
    """
    print("🔍 RAG Theory Demonstration\n")
    
    # 1. Similarity metrics
    rag_concepts = RAGConcepts()
    rag_concepts.demonstrate_similarity_metrics()
    
    # 2. Chunking strategies
    print("\n" + "="*50)
    print("📄 Document Chunking Strategies")
    print("="*50)
    
    sample_text = """
    Artificial Intelligence has revolutionized many industries. Machine learning algorithms 
    can now process vast amounts of data to identify patterns and make predictions. 
    Deep learning, a subset of machine learning, uses neural networks with multiple layers 
    to solve complex problems. Natural Language Processing enables computers to understand 
    and generate human language. Computer vision allows machines to interpret visual information. 
    These technologies are transforming healthcare, finance, transportation, and many other sectors.
    """
    
    chunking = ChunkingStrategies()
    
    print("\n1. Fixed-size chunking:")
    fixed_chunks = chunking.fixed_size_chunking(sample_text, chunk_size=100, overlap=20)
    for i, chunk in enumerate(fixed_chunks, 1):
        print(f"   Chunk {i}: {chunk[:50]}...")
    
    print(f"\n2. Sentence-based chunking:")
    sentence_chunks = chunking.sentence_chunking(sample_text, max_sentences=2)
    for i, chunk in enumerate(sentence_chunks, 1):
        print(f"   Chunk {i}: {chunk[:50]}...")
    
    # 3. Retrieval strategies
    print("\n" + "="*50)
    print("🎯 Retrieval Strategies")
    print("="*50)
    
    # Simulate similarity scores
    similarities = [0.95, 0.82, 0.76, 0.65, 0.58, 0.43, 0.31]
    doc_names = [f"Doc_{i+1}" for i in range(len(similarities))]
    
    retrieval = RetrievalStrategies()
    
    print(f"\nDocument similarities: {[f'{name}: {sim:.2f}' for name, sim in zip(doc_names, similarities)]}")
    
    # Top-k retrieval
    top_k_indices = retrieval.top_k_retrieval(similarities, k=3)
    print(f"\nTop-3 retrieval: {[doc_names[i] for i in top_k_indices]}")
    
    # Threshold retrieval
    threshold_indices = retrieval.threshold_retrieval(similarities, threshold=0.7)
    print(f"Threshold (>0.7) retrieval: {[doc_names[i] for i in threshold_indices]}")
    
    print("\n✅ RAG theory demonstration complete!")
    print("Next: Explore 02-implementation/ for hands-on RAG building")


if __name__ == "__main__":
    demonstrate_rag_concepts()
