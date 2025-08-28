"""
Context optimization techniques for RAG systems.

This module implements various methods for optimizing context selection,
compression, and management to improve RAG performance within token limits.
"""

import re
import math
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import heapq

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None
    np = None

try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


@dataclass
class ContextChunk:
    """Represents a chunk of context with relevance metadata."""
    content: str
    relevance_score: float
    position: int
    source_doc: str
    chunk_type: str  # 'sentence', 'paragraph', 'section'
    metadata: Dict[str, Any]


@dataclass
class OptimizedContext:
    """Represents optimized context with compression metadata."""
    original_content: str
    optimized_content: str
    compression_ratio: float
    token_reduction: int
    optimization_method: str
    quality_score: float
    metadata: Dict[str, Any]


class BaseContextOptimizer(ABC):
    """Abstract base class for context optimization methods."""
    
    @abstractmethod
    def optimize_context(self, context: str, query: str, 
                        max_tokens: int = 2048) -> OptimizedContext:
        """Optimize context for the given query and token limit."""
        pass


class RelevanceBasedSelector(BaseContextOptimizer):
    """Select most relevant context chunks based on query similarity."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', chunk_type: str = 'sentence'):
        self.chunk_type = chunk_type
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        if NLTK_AVAILABLE:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
    
    def optimize_context(self, context: str, query: str, 
                        max_tokens: int = 2048) -> OptimizedContext:
        """Select most relevant context chunks."""
        # Split context into chunks
        chunks = self._split_into_chunks(context)
        
        if not chunks:
            return OptimizedContext(
                original_content=context,
                optimized_content=context,
                compression_ratio=1.0,
                token_reduction=0,
                optimization_method='relevance_selection',
                quality_score=1.0,
                metadata={'num_chunks': 0}
            )
        
        # Score chunks by relevance
        scored_chunks = self._score_chunks(chunks, query)
        
        # Select top chunks within token limit
        selected_chunks = self._select_within_limit(scored_chunks, max_tokens)
        
        # Combine selected chunks
        optimized_content = self._combine_chunks(selected_chunks)
        
        # Calculate metrics
        original_tokens = self._estimate_tokens(context)
        optimized_tokens = self._estimate_tokens(optimized_content)
        compression_ratio = optimized_tokens / original_tokens if original_tokens > 0 else 1.0
        
        return OptimizedContext(
            original_content=context,
            optimized_content=optimized_content,
            compression_ratio=compression_ratio,
            token_reduction=original_tokens - optimized_tokens,
            optimization_method='relevance_selection',
            quality_score=self._calculate_quality_score(selected_chunks),
            metadata={
                'num_original_chunks': len(chunks),
                'num_selected_chunks': len(selected_chunks),
                'avg_relevance_score': np.mean([chunk.relevance_score for chunk in selected_chunks]) if selected_chunks and np else 0
            }
        )
    
    def _split_into_chunks(self, context: str) -> List[ContextChunk]:
        """Split context into chunks based on chunk_type."""
        chunks = []
        
        if self.chunk_type == 'sentence':
            if NLTK_AVAILABLE:
                sentences = sent_tokenize(context)
            else:
                sentences = re.split(r'[.!?]+', context)
                sentences = [s.strip() for s in sentences if s.strip()]
            
            for i, sentence in enumerate(sentences):
                if sentence.strip():
                    chunk = ContextChunk(
                        content=sentence.strip(),
                        relevance_score=0.0,
                        position=i,
                        source_doc='context',
                        chunk_type='sentence',
                        metadata={}
                    )
                    chunks.append(chunk)
        
        elif self.chunk_type == 'paragraph':
            paragraphs = context.split('\n\n')
            for i, paragraph in enumerate(paragraphs):
                if paragraph.strip():
                    chunk = ContextChunk(
                        content=paragraph.strip(),
                        relevance_score=0.0,
                        position=i,
                        source_doc='context',
                        chunk_type='paragraph',
                        metadata={}
                    )
                    chunks.append(chunk)
        
        else:  # Default to fixed-size chunks
            words = context.split()
            chunk_size = 100  # words per chunk
            
            for i in range(0, len(words), chunk_size):
                chunk_words = words[i:i + chunk_size]
                chunk_content = ' '.join(chunk_words)
                
                chunk = ContextChunk(
                    content=chunk_content,
                    relevance_score=0.0,
                    position=i // chunk_size,
                    source_doc='context',
                    chunk_type='fixed',
                    metadata={}
                )
                chunks.append(chunk)
        
        return chunks
    
    def _score_chunks(self, chunks: List[ContextChunk], query: str) -> List[ContextChunk]:
        """Score chunks by relevance to query."""
        if self.model and SENTENCE_TRANSFORMERS_AVAILABLE:
            # Use semantic similarity
            query_embedding = self.model.encode([query])[0]
            chunk_contents = [chunk.content for chunk in chunks]
            chunk_embeddings = self.model.encode(chunk_contents)
            
            for i, chunk in enumerate(chunks):
                similarity = np.dot(query_embedding, chunk_embeddings[i]) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embeddings[i])
                )
                chunk.relevance_score = float(similarity)
        else:
            # Use keyword overlap as fallback
            query_words = set(query.lower().split())
            query_words = query_words - self.stop_words
            
            for chunk in chunks:
                chunk_words = set(chunk.content.lower().split())
                chunk_words = chunk_words - self.stop_words
                
                if not query_words or not chunk_words:
                    chunk.relevance_score = 0.0
                else:
                    overlap = len(query_words.intersection(chunk_words))
                    union = len(query_words.union(chunk_words))
                    chunk.relevance_score = overlap / union  # Jaccard similarity
        
        return chunks
    
    def _select_within_limit(self, chunks: List[ContextChunk], max_tokens: int) -> List[ContextChunk]:
        """Select top chunks within token limit."""
        # Sort by relevance score (descending)
        sorted_chunks = sorted(chunks, key=lambda x: x.relevance_score, reverse=True)
        
        selected_chunks = []
        current_tokens = 0
        
        for chunk in sorted_chunks:
            chunk_tokens = self._estimate_tokens(chunk.content)
            
            if current_tokens + chunk_tokens <= max_tokens:
                selected_chunks.append(chunk)
                current_tokens += chunk_tokens
            else:
                # Try to fit a truncated version
                remaining_tokens = max_tokens - current_tokens
                if remaining_tokens > 50:  # Minimum meaningful chunk size
                    truncated_content = self._truncate_to_tokens(chunk.content, remaining_tokens)
                    if truncated_content:
                        truncated_chunk = ContextChunk(
                            content=truncated_content,
                            relevance_score=chunk.relevance_score * 0.8,  # Penalty for truncation
                            position=chunk.position,
                            source_doc=chunk.source_doc,
                            chunk_type=chunk.chunk_type + '_truncated',
                            metadata={**chunk.metadata, 'truncated': True}
                        )
                        selected_chunks.append(truncated_chunk)
                break
        
        # Sort selected chunks by original position to maintain coherence
        selected_chunks.sort(key=lambda x: x.position)
        
        return selected_chunks
    
    def _combine_chunks(self, chunks: List[ContextChunk]) -> str:
        """Combine selected chunks into coherent text."""
        if not chunks:
            return ""
        
        # Group consecutive chunks
        groups = []
        current_group = [chunks[0]]
        
        for i in range(1, len(chunks)):
            if chunks[i].position == chunks[i-1].position + 1:
                current_group.append(chunks[i])
            else:
                groups.append(current_group)
                current_group = [chunks[i]]
        
        groups.append(current_group)
        
        # Combine groups with separators
        combined_parts = []
        for group in groups:
            group_content = ' '.join(chunk.content for chunk in group)
            combined_parts.append(group_content)
        
        # Use different separators based on chunk type
        if chunks[0].chunk_type == 'paragraph':
            return '\n\n'.join(combined_parts)
        else:
            return ' '.join(combined_parts)
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough approximation)."""
        # Simple approximation: 1 token ≈ 0.75 words
        words = len(text.split())
        return int(words / 0.75)
    
    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to approximately max_tokens."""
        words = text.split()
        max_words = int(max_tokens * 0.75)
        
        if len(words) <= max_words:
            return text
        
        # Truncate and try to end at sentence boundary
        truncated_words = words[:max_words]
        truncated_text = ' '.join(truncated_words)
        
        # Find last sentence boundary
        last_sentence_end = max(
            truncated_text.rfind('.'),
            truncated_text.rfind('!'),
            truncated_text.rfind('?')
        )
        
        if last_sentence_end > len(truncated_text) * 0.7:  # Keep if at least 70% remains
            return truncated_text[:last_sentence_end + 1]
        
        return truncated_text
    
    def _calculate_quality_score(self, chunks: List[ContextChunk]) -> float:
        """Calculate quality score for selected chunks."""
        if not chunks:
            return 0.0
        
        # Average relevance score
        avg_relevance = sum(chunk.relevance_score for chunk in chunks) / len(chunks)
        
        # Coherence penalty for non-consecutive chunks
        positions = [chunk.position for chunk in chunks]
        positions.sort()
        
        gaps = sum(1 for i in range(1, len(positions)) 
                  if positions[i] - positions[i-1] > 1)
        coherence_penalty = gaps * 0.1
        
        return max(0.0, avg_relevance - coherence_penalty)


class TextCompressor(BaseContextOptimizer):
    """Compress text by removing redundant information."""
    
    def __init__(self, compression_methods: List[str] = None):
        self.compression_methods = compression_methods or [
            'remove_stopwords', 'remove_redundancy', 'extract_keywords', 'summarize_sentences'
        ]
        
        if NLTK_AVAILABLE:
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
    
    def optimize_context(self, context: str, query: str, 
                        max_tokens: int = 2048) -> OptimizedContext:
        """Compress context using various methods."""
        original_content = context
        compressed_content = context
        
        # Apply compression methods sequentially
        for method in self.compression_methods:
            if self._estimate_tokens(compressed_content) <= max_tokens:
                break
            
            if method == 'remove_stopwords':
                compressed_content = self._remove_stopwords(compressed_content, query)
            elif method == 'remove_redundancy':
                compressed_content = self._remove_redundancy(compressed_content)
            elif method == 'extract_keywords':
                compressed_content = self._extract_keywords(compressed_content, query)
            elif method == 'summarize_sentences':
                compressed_content = self._summarize_sentences(compressed_content, query, max_tokens)
        
        # Final truncation if still over limit
        if self._estimate_tokens(compressed_content) > max_tokens:
            compressed_content = self._truncate_to_tokens(compressed_content, max_tokens)
        
        # Calculate metrics
        original_tokens = self._estimate_tokens(original_content)
        compressed_tokens = self._estimate_tokens(compressed_content)
        compression_ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0
        
        return OptimizedContext(
            original_content=original_content,
            optimized_content=compressed_content,
            compression_ratio=compression_ratio,
            token_reduction=original_tokens - compressed_tokens,
            optimization_method='text_compression',
            quality_score=self._calculate_compression_quality(original_content, compressed_content, query),
            metadata={'compression_methods': self.compression_methods}
        )
    
    def _remove_stopwords(self, text: str, query: str) -> str:
        """Remove stopwords while preserving query-relevant terms."""
        query_words = set(query.lower().split())
        important_stopwords = query_words.intersection(self.stop_words)
        
        words = text.split()
        filtered_words = []
        
        for word in words:
            word_lower = word.lower().strip('.,!?;:')
            if (word_lower not in self.stop_words or 
                word_lower in important_stopwords or
                len(word) > 10):  # Keep long words even if they're stopwords
                filtered_words.append(word)
        
        return ' '.join(filtered_words)
    
    def _remove_redundancy(self, text: str) -> str:
        """Remove redundant sentences."""
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 2:
            return text
        
        # Simple redundancy detection based on word overlap
        unique_sentences = []
        seen_content = set()
        
        for sentence in sentences:
            words = set(sentence.lower().split())
            words = words - self.stop_words
            
            # Check similarity with existing sentences
            is_redundant = False
            for existing_words in seen_content:
                if len(words) > 0 and len(existing_words) > 0:
                    overlap = len(words.intersection(existing_words))
                    union = len(words.union(existing_words))
                    similarity = overlap / union
                    
                    if similarity > 0.7:  # High similarity threshold
                        is_redundant = True
                        break
            
            if not is_redundant:
                unique_sentences.append(sentence)
                seen_content.add(frozenset(words))
        
        return ' '.join(unique_sentences)
    
    def _extract_keywords(self, text: str, query: str) -> str:
        """Extract sentences containing important keywords."""
        query_words = set(query.lower().split())
        query_words = query_words - self.stop_words
        
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        # Score sentences by keyword presence
        scored_sentences = []
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            sentence_words = sentence_words - self.stop_words
            
            # Calculate keyword overlap
            overlap = len(query_words.intersection(sentence_words))
            score = overlap / len(query_words) if query_words else 0
            
            scored_sentences.append((sentence, score))
        
        # Sort by score and keep top sentences
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Keep sentences with score > 0 or top 50% if none have keywords
        keyword_sentences = [s for s, score in scored_sentences if score > 0]
        
        if not keyword_sentences:
            # Keep top half of sentences
            num_keep = max(1, len(scored_sentences) // 2)
            keyword_sentences = [s for s, _ in scored_sentences[:num_keep]]
        
        return ' '.join(keyword_sentences)
    
    def _summarize_sentences(self, text: str, query: str, max_tokens: int) -> str:
        """Summarize by selecting most important sentences."""
        if NLTK_AVAILABLE:
            sentences = sent_tokenize(text)
        else:
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 3:
            return text
        
        # Score sentences by multiple factors
        query_words = set(query.lower().split())
        query_words = query_words - self.stop_words
        
        scored_sentences = []
        for i, sentence in enumerate(sentences):
            sentence_words = set(sentence.lower().split())
            sentence_words = sentence_words - self.stop_words
            
            # Multiple scoring factors
            keyword_score = len(query_words.intersection(sentence_words)) / len(query_words) if query_words else 0
            position_score = 1.0 / (i + 1)  # Earlier sentences get higher scores
            length_score = min(1.0, len(sentence.split()) / 20)  # Prefer moderate length
            
            total_score = 0.5 * keyword_score + 0.3 * position_score + 0.2 * length_score
            scored_sentences.append((sentence, total_score))
        
        # Sort by score and select within token limit
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        selected_sentences = []
        current_tokens = 0
        
        for sentence, score in scored_sentences:
            sentence_tokens = self._estimate_tokens(sentence)
            if current_tokens + sentence_tokens <= max_tokens:
                selected_sentences.append(sentence)
                current_tokens += sentence_tokens
            else:
                break
        
        return ' '.join(selected_sentences)
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count."""
        words = len(text.split())
        return int(words / 0.75)
    
    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to token limit."""
        words = text.split()
        max_words = int(max_tokens * 0.75)
        
        if len(words) <= max_words:
            return text
        
        return ' '.join(words[:max_words])
    
    def _calculate_compression_quality(self, original: str, compressed: str, query: str) -> float:
        """Calculate quality score for compression."""
        # Simple quality metric based on query term preservation
        query_words = set(query.lower().split())
        original_words = set(original.lower().split())
        compressed_words = set(compressed.lower().split())
        
        # Query term preservation
        query_in_original = len(query_words.intersection(original_words))
        query_in_compressed = len(query_words.intersection(compressed_words))
        
        preservation_ratio = query_in_compressed / query_in_original if query_in_original > 0 else 1.0
        
        # Compression efficiency
        compression_ratio = len(compressed) / len(original) if len(original) > 0 else 1.0
        
        # Balance preservation and compression
        return 0.7 * preservation_ratio + 0.3 * (1 - compression_ratio)


class HybridContextOptimizer:
    """Hybrid optimizer combining multiple optimization strategies."""
    
    def __init__(self, 
                 relevance_weight: float = 0.6,
                 compression_weight: float = 0.4):
        self.relevance_weight = relevance_weight
        self.compression_weight = compression_weight
        
        self.relevance_optimizer = RelevanceBasedSelector()
        self.compression_optimizer = TextCompressor()
    
    def optimize_context(self, context: str, query: str, 
                        max_tokens: int = 2048) -> OptimizedContext:
        """Optimize using hybrid approach."""
        # First pass: relevance-based selection
        relevance_result = self.relevance_optimizer.optimize_context(
            context, query, max_tokens
        )
        
        # Second pass: compression on selected content
        if self._estimate_tokens(relevance_result.optimized_content) > max_tokens * 0.9:
            compression_result = self.compression_optimizer.optimize_context(
                relevance_result.optimized_content, query, max_tokens
            )
            final_content = compression_result.optimized_content
        else:
            final_content = relevance_result.optimized_content
        
        # Calculate combined metrics
        original_tokens = self._estimate_tokens(context)
        final_tokens = self._estimate_tokens(final_content)
        compression_ratio = final_tokens / original_tokens if original_tokens > 0 else 1.0
        
        # Combined quality score
        quality_score = (
            self.relevance_weight * relevance_result.quality_score +
            self.compression_weight * (1 - compression_ratio)
        )
        
        return OptimizedContext(
            original_content=context,
            optimized_content=final_content,
            compression_ratio=compression_ratio,
            token_reduction=original_tokens - final_tokens,
            optimization_method='hybrid',
            quality_score=quality_score,
            metadata={
                'relevance_score': relevance_result.quality_score,
                'compression_ratio': compression_ratio,
                'methods_used': ['relevance_selection', 'text_compression']
            }
        )
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count."""
        words = len(text.split())
        return int(words / 0.75)


# Example usage and testing
if __name__ == "__main__":
    # Sample context for testing
    sample_context = """
    Machine learning is a subset of artificial intelligence (AI) that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.
    
    The process of learning begins with observations or data, such as examples, direct experience, or instruction, in order to look for patterns in data and make better decisions in the future based on the examples that we provide. The primary aim is to allow the computers to learn automatically without human intervention or assistance and adjust actions accordingly.
    
    Some machine learning methods include supervised learning, unsupervised learning, and reinforcement learning. Supervised learning uses labeled training data to learn a mapping from inputs to outputs. Unsupervised learning finds hidden patterns or intrinsic structures in input data. Reinforcement learning is about taking suitable action to maximize reward in a particular situation.
    
    Deep learning is a subset of machine learning that uses neural networks with multiple layers. These neural networks attempt to simulate the behavior of the human brain—albeit far from matching its ability—allowing it to "learn" from large amounts of data. While a neural network with a single layer can still make approximate predictions, additional hidden layers can help to optimize and refine for accuracy.
    
    Applications of machine learning are vast and include recommendation systems, image recognition, natural language processing, fraud detection, and autonomous vehicles. The field continues to evolve rapidly with new algorithms and techniques being developed regularly.
    """
    
    test_queries = [
        "what is supervised learning",
        "neural networks and deep learning",
        "machine learning applications"
    ]
    
    print("Testing Context Optimization Methods")
    print("=" * 60)
    
    # Initialize optimizers
    optimizers = {
        'Relevance-Based': RelevanceBasedSelector(),
        'Text Compression': TextCompressor(),
        'Hybrid': HybridContextOptimizer()
    }
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-" * 40)
        
        original_tokens = len(sample_context.split()) // 0.75
        print(f"Original context: {int(original_tokens)} tokens")
        
        for optimizer_name, optimizer in optimizers.items():
            try:
                result = optimizer.optimize_context(sample_context, query, max_tokens=150)
                
                print(f"\n{optimizer_name}:")
                print(f"  Optimized tokens: {len(result.optimized_content.split()) // 0.75:.0f}")
                print(f"  Compression ratio: {result.compression_ratio:.2f}")
                print(f"  Quality score: {result.quality_score:.2f}")
                print(f"  Token reduction: {result.token_reduction}")
                print(f"  Method: {result.optimization_method}")
                
                # Show first 200 characters of optimized content
                preview = result.optimized_content[:200] + "..." if len(result.optimized_content) > 200 else result.optimized_content
                print(f"  Preview: {preview}")
                
            except Exception as e:
                print(f"\n{optimizer_name}: Error - {e}")
        
        print("=" * 60)
