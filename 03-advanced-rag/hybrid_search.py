"""
Hybrid search implementation combining dense and sparse retrieval methods.

This module implements various hybrid search strategies that combine vector similarity
search with traditional keyword-based search methods for improved retrieval quality.
"""

import re
import math
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
from collections import Counter, defaultdict

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


@dataclass
class SearchResult:
    """Represents a search result with score and metadata."""
    doc_id: str
    content: str
    score: float
    metadata: Dict[str, Any]
    retrieval_method: str
    rank: int = 0


class BaseRetriever(ABC):
    """Abstract base class for all retrieval methods."""
    
    @abstractmethod
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents for retrieval."""
        pass
    
    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Search for relevant documents."""
        pass


class BM25Retriever(BaseRetriever):
    """BM25 (Best Matching 25) sparse retrieval implementation."""
    
    def __init__(self, k1: float = 1.2, b: float = 0.75, use_stemming: bool = True):
        self.k1 = k1  # Term frequency saturation parameter
        self.b = b    # Length normalization parameter
        self.use_stemming = use_stemming
        
        # Initialize NLTK components
        if NLTK_AVAILABLE and use_stemming:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            self.stemmer = PorterStemmer()
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stemmer = None
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
        
        # Index storage
        self.documents = []
        self.doc_frequencies = defaultdict(int)  # Document frequency for each term
        self.term_frequencies = []  # Term frequencies for each document
        self.doc_lengths = []  # Document lengths
        self.avg_doc_length = 0
        self.vocab = set()
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text: tokenize, lowercase, remove stopwords, stem."""
        # Simple tokenization if NLTK not available
        if NLTK_AVAILABLE:
            tokens = word_tokenize(text.lower())
        else:
            tokens = re.findall(r'\b\w+\b', text.lower())
        
        # Remove stopwords
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # Stem tokens
        if self.stemmer and self.use_stemming:
            tokens = [self.stemmer.stem(token) for token in tokens]
        
        return tokens
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents for BM25 retrieval."""
        self.documents = documents
        self.term_frequencies = []
        self.doc_lengths = []
        self.doc_frequencies = defaultdict(int)
        self.vocab = set()
        
        # Process each document
        for doc in documents:
            content = doc.get('content', '')
            tokens = self._preprocess_text(content)
            
            # Calculate term frequencies for this document
            tf = Counter(tokens)
            self.term_frequencies.append(tf)
            self.doc_lengths.append(len(tokens))
            
            # Update document frequencies and vocabulary
            unique_terms = set(tokens)
            for term in unique_terms:
                self.doc_frequencies[term] += 1
            self.vocab.update(unique_terms)
        
        # Calculate average document length
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0
    
    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Search using BM25 scoring."""
        query_terms = self._preprocess_text(query)
        
        if not query_terms:
            return []
        
        scores = []
        n_docs = len(self.documents)
        
        # Calculate BM25 score for each document
        for doc_idx, doc in enumerate(self.documents):
            score = 0.0
            tf_doc = self.term_frequencies[doc_idx]
            doc_length = self.doc_lengths[doc_idx]
            
            for term in query_terms:
                if term in tf_doc:
                    # Term frequency in document
                    tf = tf_doc[term]
                    
                    # Document frequency
                    df = self.doc_frequencies[term]
                    
                    # IDF calculation
                    idf = math.log((n_docs - df + 0.5) / (df + 0.5))
                    
                    # BM25 score calculation
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
                    
                    score += idf * (numerator / denominator)
            
            scores.append((doc_idx, score))
        
        # Sort by score and return top results
        scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for rank, (doc_idx, score) in enumerate(scores[:top_k]):
            if score > 0:  # Only return documents with positive scores
                result = SearchResult(
                    doc_id=self.documents[doc_idx].get('id', str(doc_idx)),
                    content=self.documents[doc_idx].get('content', ''),
                    score=score,
                    metadata=self.documents[doc_idx].get('metadata', {}),
                    retrieval_method='bm25',
                    rank=rank
                )
                results.append(result)
        
        return results


class DenseRetriever(BaseRetriever):
    """Dense retrieval using sentence embeddings."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is required for dense retrieval")
        
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents by computing embeddings."""
        self.documents = documents
        
        # Extract content for embedding
        contents = [doc.get('content', '') for doc in documents]
        
        # Compute embeddings
        self.embeddings = self.model.encode(contents, convert_to_tensor=False)
    
    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Search using cosine similarity of embeddings."""
        if self.embeddings is None:
            return []
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_tensor=False)[0]
        
        # Calculate cosine similarities
        similarities = []
        for doc_idx, doc_embedding in enumerate(self.embeddings):
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append((doc_idx, similarity))
        
        # Sort by similarity and return top results
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for rank, (doc_idx, similarity) in enumerate(similarities[:top_k]):
            result = SearchResult(
                doc_id=self.documents[doc_idx].get('id', str(doc_idx)),
                content=self.documents[doc_idx].get('content', ''),
                score=similarity,
                metadata=self.documents[doc_idx].get('metadata', {}),
                retrieval_method='dense',
                rank=rank
            )
            results.append(result)
        
        return results


class HybridRetriever:
    """Hybrid retriever combining dense and sparse methods."""
    
    def __init__(self, 
                 dense_retriever: DenseRetriever,
                 sparse_retriever: BM25Retriever,
                 fusion_method: str = 'rrf',  # 'rrf', 'weighted', 'interleave'
                 dense_weight: float = 0.7,
                 sparse_weight: float = 0.3,
                 rrf_k: int = 60):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.fusion_method = fusion_method
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents in both retrievers."""
        self.dense_retriever.index_documents(documents)
        self.sparse_retriever.index_documents(documents)
    
    def search(self, query: str, top_k: int = 10, 
               retrieve_k: Optional[int] = None) -> List[SearchResult]:
        """Search using hybrid approach."""
        if retrieve_k is None:
            retrieve_k = min(top_k * 2, 50)  # Retrieve more initially
        
        # Get results from both retrievers
        dense_results = self.dense_retriever.search(query, retrieve_k)
        sparse_results = self.sparse_retriever.search(query, retrieve_k)
        
        # Fuse results based on selected method
        if self.fusion_method == 'rrf':
            return self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)
        elif self.fusion_method == 'weighted':
            return self._weighted_fusion(dense_results, sparse_results, top_k)
        elif self.fusion_method == 'interleave':
            return self._interleave_fusion(dense_results, sparse_results, top_k)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
    
    def _reciprocal_rank_fusion(self, dense_results: List[SearchResult], 
                               sparse_results: List[SearchResult], 
                               top_k: int) -> List[SearchResult]:
        """Reciprocal Rank Fusion (RRF) for combining results."""
        # Create mapping from doc_id to results
        doc_scores = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results):
            doc_id = result.doc_id
            rrf_score = 1 / (self.rrf_k + rank + 1)
            doc_scores[doc_id] = {
                'rrf_score': rrf_score,
                'dense_score': result.score,
                'dense_rank': rank,
                'sparse_score': 0,
                'sparse_rank': float('inf'),
                'result': result
            }
        
        # Process sparse results
        for rank, result in enumerate(sparse_results):
            doc_id = result.doc_id
            rrf_score = 1 / (self.rrf_k + rank + 1)
            
            if doc_id in doc_scores:
                doc_scores[doc_id]['rrf_score'] += rrf_score
                doc_scores[doc_id]['sparse_score'] = result.score
                doc_scores[doc_id]['sparse_rank'] = rank
            else:
                doc_scores[doc_id] = {
                    'rrf_score': rrf_score,
                    'dense_score': 0,
                    'dense_rank': float('inf'),
                    'sparse_score': result.score,
                    'sparse_rank': rank,
                    'result': result
                }
        
        # Sort by combined RRF score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
        
        # Create final results
        final_results = []
        for rank, (doc_id, scores) in enumerate(sorted_docs[:top_k]):
            result = scores['result']
            result.score = scores['rrf_score']
            result.retrieval_method = 'hybrid_rrf'
            result.rank = rank
            result.metadata.update({
                'dense_score': scores['dense_score'],
                'sparse_score': scores['sparse_score'],
                'dense_rank': scores['dense_rank'],
                'sparse_rank': scores['sparse_rank']
            })
            final_results.append(result)
        
        return final_results
    
    def _weighted_fusion(self, dense_results: List[SearchResult], 
                        sparse_results: List[SearchResult], 
                        top_k: int) -> List[SearchResult]:
        """Weighted fusion of normalized scores."""
        # Normalize scores
        dense_scores = [r.score for r in dense_results]
        sparse_scores = [r.score for r in sparse_results]
        
        if dense_scores:
            max_dense = max(dense_scores)
            min_dense = min(dense_scores)
            dense_range = max_dense - min_dense if max_dense != min_dense else 1
        else:
            max_dense = min_dense = dense_range = 1
        
        if sparse_scores:
            max_sparse = max(sparse_scores)
            min_sparse = min(sparse_scores)
            sparse_range = max_sparse - min_sparse if max_sparse != min_sparse else 1
        else:
            max_sparse = min_sparse = sparse_range = 1
        
        # Combine results
        doc_scores = {}
        
        # Process dense results
        for result in dense_results:
            normalized_score = (result.score - min_dense) / dense_range
            doc_scores[result.doc_id] = {
                'weighted_score': self.dense_weight * normalized_score,
                'dense_score': result.score,
                'sparse_score': 0,
                'result': result
            }
        
        # Process sparse results
        for result in sparse_results:
            normalized_score = (result.score - min_sparse) / sparse_range
            doc_id = result.doc_id
            
            if doc_id in doc_scores:
                doc_scores[doc_id]['weighted_score'] += self.sparse_weight * normalized_score
                doc_scores[doc_id]['sparse_score'] = result.score
            else:
                doc_scores[doc_id] = {
                    'weighted_score': self.sparse_weight * normalized_score,
                    'dense_score': 0,
                    'sparse_score': result.score,
                    'result': result
                }
        
        # Sort and return results
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]['weighted_score'], reverse=True)
        
        final_results = []
        for rank, (doc_id, scores) in enumerate(sorted_docs[:top_k]):
            result = scores['result']
            result.score = scores['weighted_score']
            result.retrieval_method = 'hybrid_weighted'
            result.rank = rank
            result.metadata.update({
                'dense_score': scores['dense_score'],
                'sparse_score': scores['sparse_score']
            })
            final_results.append(result)
        
        return final_results
    
    def _interleave_fusion(self, dense_results: List[SearchResult], 
                          sparse_results: List[SearchResult], 
                          top_k: int) -> List[SearchResult]:
        """Interleave results from both retrievers."""
        final_results = []
        seen_docs = set()
        
        max_len = max(len(dense_results), len(sparse_results))
        
        for i in range(max_len):
            # Add from dense results (prioritized)
            if i < len(dense_results) and len(final_results) < top_k:
                result = dense_results[i]
                if result.doc_id not in seen_docs:
                    result.retrieval_method = 'hybrid_interleave'
                    result.rank = len(final_results)
                    final_results.append(result)
                    seen_docs.add(result.doc_id)
            
            # Add from sparse results
            if i < len(sparse_results) and len(final_results) < top_k:
                result = sparse_results[i]
                if result.doc_id not in seen_docs:
                    result.retrieval_method = 'hybrid_interleave'
                    result.rank = len(final_results)
                    final_results.append(result)
                    seen_docs.add(result.doc_id)
        
        return final_results


class RerankerModel:
    """Simple reranking model for improving retrieval quality."""
    
    def __init__(self, method: str = 'cross_encoder'):
        self.method = method
    
    def rerank(self, query: str, results: List[SearchResult], 
               top_k: Optional[int] = None) -> List[SearchResult]:
        """Rerank results based on query-document relevance."""
        if self.method == 'cross_encoder':
            return self._cross_encoder_rerank(query, results, top_k)
        elif self.method == 'similarity':
            return self._similarity_rerank(query, results, top_k)
        else:
            return results[:top_k] if top_k else results
    
    def _cross_encoder_rerank(self, query: str, results: List[SearchResult], 
                             top_k: Optional[int] = None) -> List[SearchResult]:
        """Placeholder for cross-encoder reranking."""
        # In a real implementation, this would use a cross-encoder model
        # For now, we'll use a simple similarity-based approach
        return self._similarity_rerank(query, results, top_k)
    
    def _similarity_rerank(self, query: str, results: List[SearchResult], 
                          top_k: Optional[int] = None) -> List[SearchResult]:
        """Rerank based on simple text similarity."""
        query_words = set(query.lower().split())
        
        for result in results:
            content_words = set(result.content.lower().split())
            overlap = len(query_words.intersection(content_words))
            total_words = len(query_words.union(content_words))
            
            # Jaccard similarity
            jaccard_sim = overlap / total_words if total_words > 0 else 0
            
            # Combine with original score
            result.score = 0.7 * result.score + 0.3 * jaccard_sim
            result.metadata['rerank_score'] = jaccard_sim
        
        # Re-sort by new scores
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks
        for rank, result in enumerate(results):
            result.rank = rank
        
        return results[:top_k] if top_k else results


# Example usage and testing
if __name__ == "__main__":
    # Sample documents for testing
    documents = [
        {
            'id': 'doc1',
            'content': 'Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data.',
            'metadata': {'category': 'AI', 'author': 'AI Expert'}
        },
        {
            'id': 'doc2', 
            'content': 'Deep learning uses neural networks with multiple layers to automatically learn representations from data.',
            'metadata': {'category': 'ML', 'author': 'ML Researcher'}
        },
        {
            'id': 'doc3',
            'content': 'Natural language processing helps computers understand and generate human language using various techniques.',
            'metadata': {'category': 'NLP', 'author': 'NLP Specialist'}
        },
        {
            'id': 'doc4',
            'content': 'Computer vision enables machines to interpret and understand visual information from the world.',
            'metadata': {'category': 'CV', 'author': 'CV Engineer'}
        },
        {
            'id': 'doc5',
            'content': 'Reinforcement learning is about training agents to make decisions through interaction with an environment.',
            'metadata': {'category': 'RL', 'author': 'RL Researcher'}
        }
    ]
    
    # Test different retrieval methods
    print("Testing Hybrid Search Methods")
    print("=" * 50)
    
    # Initialize retrievers
    bm25 = BM25Retriever(k1=1.2, b=0.75)
    
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        dense = DenseRetriever()
        hybrid = HybridRetriever(dense, bm25, fusion_method='rrf')
        
        # Index documents
        dense.index_documents(documents)
        hybrid.index_documents(documents)
    
    bm25.index_documents(documents)
    
    # Test queries
    queries = [
        "neural networks and deep learning",
        "language processing techniques",
        "machine learning algorithms"
    ]
    
    for query in queries:
        print(f"\nQuery: '{query}'")
        print("-" * 30)
        
        # BM25 results
        bm25_results = bm25.search(query, top_k=3)
        print("BM25 Results:")
        for result in bm25_results:
            print(f"  {result.doc_id}: {result.score:.3f}")
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            # Dense results
            dense_results = dense.search(query, top_k=3)
            print("Dense Results:")
            for result in dense_results:
                print(f"  {result.doc_id}: {result.score:.3f}")
            
            # Hybrid results
            hybrid_results = hybrid.search(query, top_k=3)
            print("Hybrid RRF Results:")
            for result in hybrid_results:
                print(f"  {result.doc_id}: {result.score:.3f}")
        else:
            print("Dense and Hybrid search require sentence-transformers package")
