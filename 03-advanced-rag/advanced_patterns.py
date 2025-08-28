"""
Advanced RAG patterns and retrieval strategies.

This module implements sophisticated retrieval patterns that go beyond simple
similarity search, including multi-hop reasoning, parent-child retrieval,
and metadata-enhanced search.
"""

import re
import json
from typing import List, Dict, Any, Optional, Tuple, Set, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import defaultdict, deque
import heapq

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None
    np = None


@dataclass
class Document:
    """Enhanced document representation with hierarchical structure."""
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    chunks: List['DocumentChunk'] = field(default_factory=list)
    embeddings: Optional[np.ndarray] = None


@dataclass
class DocumentChunk:
    """Document chunk with enhanced metadata and relationships."""
    chunk_id: str
    content: str
    doc_id: str
    start_idx: int
    end_idx: int
    metadata: Dict[str, Any]
    parent_chunk_id: Optional[str] = None
    child_chunk_ids: List[str] = field(default_factory=list)
    related_chunk_ids: List[str] = field(default_factory=list)
    embeddings: Optional[np.ndarray] = None


@dataclass
class RetrievalResult:
    """Enhanced retrieval result with reasoning chain."""
    doc_id: str
    chunk_id: Optional[str]
    content: str
    score: float
    retrieval_method: str
    reasoning_chain: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    related_results: List['RetrievalResult'] = field(default_factory=list)


class BaseAdvancedRetriever(ABC):
    """Abstract base class for advanced retrieval patterns."""
    
    @abstractmethod
    def index_documents(self, documents: List[Document]) -> None:
        """Index documents for advanced retrieval."""
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10, **kwargs) -> List[RetrievalResult]:
        """Retrieve relevant documents using advanced patterns."""
        pass


class ParentChildRetriever(BaseAdvancedRetriever):
    """Retrieval with parent-child document relationships."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        self.documents = {}  # doc_id -> Document
        self.chunks = {}     # chunk_id -> DocumentChunk
        self.parent_child_map = defaultdict(list)  # parent_id -> [child_ids]
        self.child_parent_map = {}  # child_id -> parent_id
    
    def index_documents(self, documents: List[Document]) -> None:
        """Index documents with parent-child relationships."""
        self.documents = {doc.doc_id: doc for doc in documents}
        
        # Build parent-child mappings
        for doc in documents:
            if doc.parent_id:
                self.parent_child_map[doc.parent_id].append(doc.doc_id)
                self.child_parent_map[doc.doc_id] = doc.parent_id
            
            # Index chunks
            for chunk in doc.chunks:
                self.chunks[chunk.chunk_id] = chunk
                
                # Compute embeddings if model available
                if self.model:
                    chunk.embeddings = self.model.encode([chunk.content])[0]
    
    def retrieve(self, query: str, top_k: int = 10, 
                retrieve_parents: bool = True, 
                retrieve_children: bool = True) -> List[RetrievalResult]:
        """Retrieve with parent-child expansion."""
        if not self.model:
            return []
        
        # Encode query
        query_embedding = self.model.encode([query])[0]
        
        # Find initial matches at chunk level
        chunk_scores = []
        for chunk_id, chunk in self.chunks.items():
            if chunk.embeddings is not None:
                similarity = np.dot(query_embedding, chunk.embeddings) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embeddings)
                )
                chunk_scores.append((chunk_id, float(similarity)))
        
        # Sort by similarity
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Collect results with parent-child expansion
        results = []
        seen_docs = set()
        
        for chunk_id, score in chunk_scores[:top_k * 2]:  # Get more initially
            chunk = self.chunks[chunk_id]
            doc = self.documents[chunk.doc_id]
            
            # Add primary result
            result = RetrievalResult(
                doc_id=doc.doc_id,
                chunk_id=chunk_id,
                content=chunk.content,
                score=score,
                retrieval_method='parent_child_primary',
                reasoning_chain=[f"Direct match for chunk {chunk_id}"],
                metadata=chunk.metadata
            )
            results.append(result)
            seen_docs.add(doc.doc_id)
            
            # Add parent context if requested
            if retrieve_parents and doc.parent_id and doc.parent_id not in seen_docs:
                parent_doc = self.documents.get(doc.parent_id)
                if parent_doc:
                    parent_result = RetrievalResult(
                        doc_id=parent_doc.doc_id,
                        chunk_id=None,
                        content=parent_doc.content[:500] + "..." if len(parent_doc.content) > 500 else parent_doc.content,
                        score=score * 0.8,  # Reduced score for parent
                        retrieval_method='parent_child_parent',
                        reasoning_chain=[f"Parent context for {doc.doc_id}"],
                        metadata=parent_doc.metadata
                    )
                    results.append(parent_result)
                    seen_docs.add(parent_doc.doc_id)
            
            # Add child context if requested
            if retrieve_children and doc.doc_id in self.parent_child_map:
                for child_id in self.parent_child_map[doc.doc_id]:
                    if child_id not in seen_docs:
                        child_doc = self.documents.get(child_id)
                        if child_doc:
                            child_result = RetrievalResult(
                                doc_id=child_doc.doc_id,
                                chunk_id=None,
                                content=child_doc.content[:300] + "..." if len(child_doc.content) > 300 else child_doc.content,
                                score=score * 0.6,  # Further reduced for children
                                retrieval_method='parent_child_child',
                                reasoning_chain=[f"Child context for {doc.doc_id}"],
                                metadata=child_doc.metadata
                            )
                            results.append(child_result)
                            seen_docs.add(child_id)
            
            if len(results) >= top_k:
                break
        
        return results[:top_k]


class MultiHopRetriever(BaseAdvancedRetriever):
    """Multi-hop reasoning retrieval for complex queries."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', max_hops: int = 3):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        self.max_hops = max_hops
        self.documents = {}
        self.chunks = {}
        self.entity_mentions = defaultdict(set)  # entity -> set of chunk_ids mentioning it
        self.chunk_entities = defaultdict(set)   # chunk_id -> set of entities
    
    def index_documents(self, documents: List[Document]) -> None:
        """Index documents with entity extraction for multi-hop reasoning."""
        self.documents = {doc.doc_id: doc for doc in documents}
        
        for doc in documents:
            for chunk in doc.chunks:
                self.chunks[chunk.chunk_id] = chunk
                
                # Compute embeddings
                if self.model:
                    chunk.embeddings = self.model.encode([chunk.content])[0]
                
                # Extract entities (simple approach - could use NER)
                entities = self._extract_entities(chunk.content)
                self.chunk_entities[chunk.chunk_id] = entities
                
                for entity in entities:
                    self.entity_mentions[entity].add(chunk.chunk_id)
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Multi-hop retrieval with reasoning chains."""
        if not self.model:
            return []
        
        # Start with initial query
        current_queries = [query]
        all_results = []
        visited_chunks = set()
        
        for hop in range(self.max_hops):
            hop_results = []
            
            for current_query in current_queries:
                # Find relevant chunks for current query
                query_embedding = self.model.encode([current_query])[0]
                
                chunk_scores = []
                for chunk_id, chunk in self.chunks.items():
                    if chunk_id in visited_chunks:
                        continue
                    
                    if chunk.embeddings is not None:
                        similarity = np.dot(query_embedding, chunk.embeddings) / (
                            np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embeddings)
                        )
                        chunk_scores.append((chunk_id, float(similarity)))
                
                # Get top chunks for this hop
                chunk_scores.sort(key=lambda x: x[1], reverse=True)
                
                for chunk_id, score in chunk_scores[:5]:  # Top 5 per query per hop
                    chunk = self.chunks[chunk_id]
                    doc = self.documents[chunk.doc_id]
                    
                    reasoning_chain = [f"Hop {hop + 1}: Query '{current_query}' -> Chunk {chunk_id}"]
                    if hop > 0:
                        reasoning_chain.append(f"Following entity connections from previous hop")
                    
                    result = RetrievalResult(
                        doc_id=doc.doc_id,
                        chunk_id=chunk_id,
                        content=chunk.content,
                        score=score * (0.9 ** hop),  # Decay score with hops
                        retrieval_method=f'multi_hop_{hop + 1}',
                        reasoning_chain=reasoning_chain,
                        metadata={**chunk.metadata, 'hop': hop + 1}
                    )
                    hop_results.append(result)
                    visited_chunks.add(chunk_id)
            
            all_results.extend(hop_results)
            
            # Prepare queries for next hop based on entities in current results
            if hop < self.max_hops - 1:
                next_queries = set()
                for result in hop_results[:3]:  # Use top 3 results to generate next queries
                    entities = self.chunk_entities.get(result.chunk_id, set())
                    for entity in list(entities)[:2]:  # Max 2 entities per result
                        if len(entity.split()) <= 3:  # Avoid very long entities
                            next_queries.add(entity)
                
                current_queries = list(next_queries)[:3]  # Max 3 queries per hop
                
                if not current_queries:
                    break
        
        # Sort all results by score and return top_k
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results[:top_k]
    
    def _extract_entities(self, text: str) -> Set[str]:
        """Simple entity extraction (could be enhanced with NER)."""
        entities = set()
        
        # Extract capitalized words/phrases (simple approach)
        capitalized_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        matches = re.findall(capitalized_pattern, text)
        
        for match in matches:
            if len(match.split()) <= 3 and len(match) > 2:  # Filter reasonable entities
                entities.add(match)
        
        # Extract quoted terms
        quoted_pattern = r'"([^"]+)"'
        quoted_matches = re.findall(quoted_pattern, text)
        entities.update(quoted_matches)
        
        return entities


class MetadataEnhancedRetriever(BaseAdvancedRetriever):
    """Retrieval enhanced with metadata filtering and boosting."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        self.documents = {}
        self.chunks = {}
        self.metadata_index = defaultdict(lambda: defaultdict(set))  # field -> value -> chunk_ids
    
    def index_documents(self, documents: List[Document]) -> None:
        """Index documents with metadata indexing."""
        self.documents = {doc.doc_id: doc for doc in documents}
        
        for doc in documents:
            # Index document metadata
            for field, value in doc.metadata.items():
                if isinstance(value, (str, int, float)):
                    self.metadata_index[field][str(value)].add(doc.doc_id)
            
            for chunk in doc.chunks:
                self.chunks[chunk.chunk_id] = chunk
                
                # Compute embeddings
                if self.model:
                    chunk.embeddings = self.model.encode([chunk.content])[0]
                
                # Index chunk metadata
                for field, value in chunk.metadata.items():
                    if isinstance(value, (str, int, float)):
                        self.metadata_index[field][str(value)].add(chunk.chunk_id)
    
    def retrieve(self, query: str, top_k: int = 10,
                metadata_filters: Dict[str, Any] = None,
                metadata_boosts: Dict[str, float] = None) -> List[RetrievalResult]:
        """Retrieve with metadata filtering and boosting."""
        if not self.model:
            return []
        
        metadata_filters = metadata_filters or {}
        metadata_boosts = metadata_boosts or {}
        
        # Apply metadata filters to get candidate chunks
        candidate_chunks = set(self.chunks.keys())
        
        for field, value in metadata_filters.items():
            if field in self.metadata_index:
                matching_chunks = self.metadata_index[field].get(str(value), set())
                candidate_chunks = candidate_chunks.intersection(matching_chunks)
        
        if not candidate_chunks:
            return []
        
        # Compute similarity scores for candidates
        query_embedding = self.model.encode([query])[0]
        chunk_scores = []
        
        for chunk_id in candidate_chunks:
            chunk = self.chunks[chunk_id]
            if chunk.embeddings is not None:
                similarity = np.dot(query_embedding, chunk.embeddings) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embeddings)
                )
                
                # Apply metadata boosts
                boost_factor = 1.0
                for field, boost in metadata_boosts.items():
                    if field in chunk.metadata:
                        boost_factor *= boost
                
                final_score = float(similarity) * boost_factor
                chunk_scores.append((chunk_id, final_score, similarity))
        
        # Sort by boosted score
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Create results
        results = []
        for chunk_id, boosted_score, original_score in chunk_scores[:top_k]:
            chunk = self.chunks[chunk_id]
            doc = self.documents[chunk.doc_id]
            
            result = RetrievalResult(
                doc_id=doc.doc_id,
                chunk_id=chunk_id,
                content=chunk.content,
                score=boosted_score,
                retrieval_method='metadata_enhanced',
                reasoning_chain=[f"Metadata filtered and boosted retrieval"],
                metadata={
                    **chunk.metadata,
                    'original_score': original_score,
                    'boost_factor': boosted_score / original_score if original_score > 0 else 1.0
                }
            )
            results.append(result)
        
        return results


class HypothesisVerificationRetriever(BaseAdvancedRetriever):
    """Retrieval that generates and verifies hypotheses about query intent."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        self.documents = {}
        self.chunks = {}
        
        # Hypothesis templates
        self.hypothesis_templates = {
            'definition': "What is the definition of {topic}?",
            'process': "How does {topic} work?",
            'comparison': "How does {topic} compare to alternatives?",
            'application': "What are the applications of {topic}?",
            'benefits': "What are the benefits of {topic}?",
            'challenges': "What are the challenges with {topic}?"
        }
    
    def index_documents(self, documents: List[Document]) -> None:
        """Index documents for hypothesis verification."""
        self.documents = {doc.doc_id: doc for doc in documents}
        
        for doc in documents:
            for chunk in doc.chunks:
                self.chunks[chunk.chunk_id] = chunk
                
                if self.model:
                    chunk.embeddings = self.model.encode([chunk.content])[0]
    
    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """Retrieve using hypothesis generation and verification."""
        if not self.model:
            return []
        
        # Extract main topic from query
        topic = self._extract_topic(query)
        
        # Generate hypotheses
        hypotheses = self._generate_hypotheses(query, topic)
        
        # Test each hypothesis
        all_results = []
        for hypothesis_type, hypothesis_query in hypotheses.items():
            hypothesis_results = self._test_hypothesis(
                hypothesis_query, hypothesis_type, query
            )
            all_results.extend(hypothesis_results)
        
        # Deduplicate and rank results
        seen_chunks = set()
        final_results = []
        
        for result in sorted(all_results, key=lambda x: x.score, reverse=True):
            if result.chunk_id not in seen_chunks:
                final_results.append(result)
                seen_chunks.add(result.chunk_id)
                
                if len(final_results) >= top_k:
                    break
        
        return final_results
    
    def _extract_topic(self, query: str) -> str:
        """Extract main topic from query (simple approach)."""
        # Remove common question words
        question_words = {'what', 'how', 'why', 'when', 'where', 'who', 'which', 'is', 'are', 'does', 'do'}
        words = [word.lower() for word in query.split() if word.lower() not in question_words]
        
        # Return first few meaningful words
        return ' '.join(words[:3]) if words else query
    
    def _generate_hypotheses(self, original_query: str, topic: str) -> Dict[str, str]:
        """Generate hypotheses about query intent."""
        hypotheses = {}
        
        # Always include original query
        hypotheses['original'] = original_query
        
        # Generate hypothesis-based queries
        for hypothesis_type, template in self.hypothesis_templates.items():
            hypothesis_query = template.format(topic=topic)
            
            # Only include if different from original
            if hypothesis_query.lower() != original_query.lower():
                hypotheses[hypothesis_type] = hypothesis_query
        
        return hypotheses
    
    def _test_hypothesis(self, hypothesis_query: str, hypothesis_type: str, 
                        original_query: str) -> List[RetrievalResult]:
        """Test a specific hypothesis by retrieving relevant content."""
        query_embedding = self.model.encode([hypothesis_query])[0]
        
        chunk_scores = []
        for chunk_id, chunk in self.chunks.items():
            if chunk.embeddings is not None:
                similarity = np.dot(query_embedding, chunk.embeddings) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embeddings)
                )
                chunk_scores.append((chunk_id, float(similarity)))
        
        # Sort and get top results for this hypothesis
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for chunk_id, score in chunk_scores[:5]:  # Top 5 per hypothesis
            chunk = self.chunks[chunk_id]
            doc = self.documents[chunk.doc_id]
            
            # Adjust score based on hypothesis type relevance
            confidence_factor = self._calculate_hypothesis_confidence(
                original_query, hypothesis_query, hypothesis_type
            )
            adjusted_score = score * confidence_factor
            
            result = RetrievalResult(
                doc_id=doc.doc_id,
                chunk_id=chunk_id,
                content=chunk.content,
                score=adjusted_score,
                retrieval_method=f'hypothesis_{hypothesis_type}',
                reasoning_chain=[
                    f"Generated hypothesis: {hypothesis_query}",
                    f"Hypothesis type: {hypothesis_type}",
                    f"Confidence factor: {confidence_factor:.2f}"
                ],
                metadata={
                    **chunk.metadata,
                    'hypothesis_type': hypothesis_type,
                    'hypothesis_query': hypothesis_query,
                    'original_score': score
                }
            )
            results.append(result)
        
        return results
    
    def _calculate_hypothesis_confidence(self, original_query: str, 
                                       hypothesis_query: str, 
                                       hypothesis_type: str) -> float:
        """Calculate confidence in hypothesis relevance."""
        original_lower = original_query.lower()
        
        # Rule-based confidence based on query patterns
        if hypothesis_type == 'definition' and any(word in original_lower for word in ['what is', 'define', 'definition']):
            return 1.0
        elif hypothesis_type == 'process' and any(word in original_lower for word in ['how', 'process', 'work', 'function']):
            return 1.0
        elif hypothesis_type == 'comparison' and any(word in original_lower for word in ['compare', 'vs', 'versus', 'difference']):
            return 1.0
        elif hypothesis_type == 'application' and any(word in original_lower for word in ['use', 'application', 'apply']):
            return 1.0
        elif hypothesis_type == 'benefits' and any(word in original_lower for word in ['benefit', 'advantage', 'good']):
            return 1.0
        elif hypothesis_type == 'challenges' and any(word in original_lower for word in ['problem', 'challenge', 'issue', 'difficult']):
            return 1.0
        elif hypothesis_type == 'original':
            return 1.0
        else:
            return 0.7  # Default confidence for exploratory hypotheses


# Example usage and testing
if __name__ == "__main__":
    # Create sample documents with hierarchical structure
    sample_docs = [
        Document(
            doc_id="ml_overview",
            content="Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.",
            metadata={"category": "overview", "difficulty": "beginner", "topic": "machine_learning"},
            chunks=[
                DocumentChunk(
                    chunk_id="ml_overview_1",
                    content="Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.",
                    doc_id="ml_overview",
                    start_idx=0,
                    end_idx=100,
                    metadata={"type": "definition"}
                )
            ]
        ),
        Document(
            doc_id="supervised_learning",
            content="Supervised learning uses labeled training data to learn a mapping from inputs to outputs.",
            metadata={"category": "technique", "difficulty": "intermediate", "topic": "supervised_learning"},
            parent_id="ml_overview",
            chunks=[
                DocumentChunk(
                    chunk_id="supervised_1",
                    content="Supervised learning uses labeled training data to learn a mapping from inputs to outputs.",
                    doc_id="supervised_learning",
                    start_idx=0,
                    end_idx=80,
                    metadata={"type": "definition"}
                )
            ]
        )
    ]
    
    # Update parent-child relationships
    sample_docs[0].children_ids = ["supervised_learning"]
    
    print("Testing Advanced RAG Patterns")
    print("=" * 50)
    
    # Test different retrieval patterns
    retrievers = {}
    
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        retrievers = {
            'Parent-Child': ParentChildRetriever(),
            'Multi-Hop': MultiHopRetriever(max_hops=2),
            'Metadata Enhanced': MetadataEnhancedRetriever(),
            'Hypothesis Verification': HypothesisVerificationRetriever()
        }
        
        # Index documents
        for name, retriever in retrievers.items():
            retriever.index_documents(sample_docs)
    
    test_queries = [
        "what is supervised learning",
        "machine learning techniques"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-" * 30)
        
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            print("Sentence transformers not available - install to test advanced patterns")
            continue
        
        for retriever_name, retriever in retrievers.items():
            try:
                results = retriever.retrieve(query, top_k=3)
                
                print(f"\n{retriever_name} Results:")
                for i, result in enumerate(results, 1):
                    print(f"  {i}. Doc: {result.doc_id}")
                    print(f"     Score: {result.score:.3f}")
                    print(f"     Method: {result.retrieval_method}")
                    if result.reasoning_chain:
                        print(f"     Reasoning: {result.reasoning_chain[0]}")
                    print(f"     Content: {result.content[:100]}...")
                    
            except Exception as e:
                print(f"\n{retriever_name}: Error - {e}")
    
    print("\n" + "=" * 50)
