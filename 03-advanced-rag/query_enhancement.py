"""
Query enhancement techniques for improving RAG retrieval quality.

This module implements various query processing and enhancement methods to improve
the effectiveness of retrieval in RAG systems.
"""

import re
import random
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json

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
    from nltk.corpus import wordnet, stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


@dataclass
class EnhancedQuery:
    """Represents an enhanced query with metadata."""
    original_query: str
    enhanced_queries: List[str]
    expansion_terms: List[str]
    query_type: str
    confidence: float
    metadata: Dict[str, Any]


class BaseQueryEnhancer(ABC):
    """Abstract base class for query enhancement methods."""
    
    @abstractmethod
    def enhance_query(self, query: str) -> EnhancedQuery:
        """Enhance the input query."""
        pass


class QueryExpander(BaseQueryEnhancer):
    """Expand queries with synonyms and related terms."""
    
    def __init__(self, use_wordnet: bool = True, use_embeddings: bool = True,
                 model_name: str = 'all-MiniLM-L6-v2'):
        self.use_wordnet = use_wordnet and NLTK_AVAILABLE
        self.use_embeddings = use_embeddings and SENTENCE_TRANSFORMERS_AVAILABLE
        
        if self.use_wordnet:
            try:
                nltk.data.find('corpora/wordnet')
            except LookupError:
                nltk.download('wordnet', quiet=True)
            
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            self.lemmatizer = WordNetLemmatizer()
            self.stop_words = set(stopwords.words('english'))
        
        if self.use_embeddings:
            self.model = SentenceTransformer(model_name)
        
        # Domain-specific term mappings
        self.domain_expansions = {
            'ml': ['machine learning', 'artificial intelligence', 'AI', 'algorithms', 'models'],
            'ai': ['artificial intelligence', 'machine learning', 'ML', 'neural networks', 'deep learning'],
            'nlp': ['natural language processing', 'text processing', 'language models', 'linguistics'],
            'cv': ['computer vision', 'image processing', 'visual recognition', 'image analysis'],
            'dl': ['deep learning', 'neural networks', 'artificial neural networks', 'backpropagation']
        }
    
    def enhance_query(self, query: str) -> EnhancedQuery:
        """Expand query with synonyms and related terms."""
        expansion_terms = []
        enhanced_queries = [query]  # Start with original
        
        # Domain-specific expansion
        domain_terms = self._get_domain_expansions(query)
        expansion_terms.extend(domain_terms)
        
        # WordNet-based expansion
        if self.use_wordnet:
            wordnet_terms = self._get_wordnet_expansions(query)
            expansion_terms.extend(wordnet_terms)
        
        # Embedding-based expansion (placeholder - would need a vocabulary)
        if self.use_embeddings:
            embedding_terms = self._get_embedding_expansions(query)
            expansion_terms.extend(embedding_terms)
        
        # Create expanded queries
        if expansion_terms:
            # Add expansion terms to original query
            expanded_query = query + " " + " ".join(expansion_terms[:5])  # Limit to 5 terms
            enhanced_queries.append(expanded_query)
            
            # Create alternative formulations
            alternative_query = self._create_alternative_formulation(query, expansion_terms)
            if alternative_query != query:
                enhanced_queries.append(alternative_query)
        
        return EnhancedQuery(
            original_query=query,
            enhanced_queries=enhanced_queries,
            expansion_terms=expansion_terms,
            query_type='expanded',
            confidence=0.8,
            metadata={'expansion_methods': ['domain', 'wordnet', 'embeddings']}
        )
    
    def _get_domain_expansions(self, query: str) -> List[str]:
        """Get domain-specific expansions."""
        query_lower = query.lower()
        expansions = []
        
        for domain, terms in self.domain_expansions.items():
            if domain in query_lower:
                expansions.extend([term for term in terms if term.lower() not in query_lower])
        
        # Check for specific terms
        if any(term in query_lower for term in ['neural', 'network', 'deep']):
            expansions.extend(['deep learning', 'artificial neural networks'])
        
        if any(term in query_lower for term in ['language', 'text', 'nlp']):
            expansions.extend(['natural language processing', 'text mining'])
        
        return list(set(expansions))  # Remove duplicates
    
    def _get_wordnet_expansions(self, query: str) -> List[str]:
        """Get WordNet-based synonyms."""
        if not self.use_wordnet:
            return []
        
        tokens = word_tokenize(query.lower())
        tokens = [token for token in tokens if token not in self.stop_words and token.isalpha()]
        
        synonyms = []
        for token in tokens:
            # Get synsets for the token
            synsets = wordnet.synsets(token)
            for synset in synsets[:2]:  # Limit to first 2 synsets
                for lemma in synset.lemmas()[:3]:  # Limit to 3 lemmas per synset
                    synonym = lemma.name().replace('_', ' ')
                    if synonym.lower() != token and synonym not in synonyms:
                        synonyms.append(synonym)
        
        return synonyms[:10]  # Limit total synonyms
    
    def _get_embedding_expansions(self, query: str) -> List[str]:
        """Get embedding-based similar terms (placeholder implementation)."""
        # In a real implementation, this would use a pre-built vocabulary
        # with embeddings to find similar terms
        return []
    
    def _create_alternative_formulation(self, query: str, expansion_terms: List[str]) -> str:
        """Create alternative query formulation."""
        # Simple reformulation by adding "about" or "related to"
        if expansion_terms:
            return f"information about {query} {expansion_terms[0]}"
        return query


class MultiQueryGenerator(BaseQueryEnhancer):
    """Generate multiple query variations for improved recall."""
    
    def __init__(self, num_queries: int = 3, variation_methods: List[str] = None):
        self.num_queries = num_queries
        self.variation_methods = variation_methods or ['paraphrase', 'perspective', 'specificity']
        
        # Templates for different query variations
        self.paraphrase_templates = [
            "What is {query}?",
            "Explain {query}",
            "Tell me about {query}",
            "How does {query} work?",
            "What are the key concepts of {query}?",
            "Describe {query} in detail"
        ]
        
        self.perspective_templates = [
            "From a technical perspective, {query}",
            "In practical terms, {query}",
            "The fundamentals of {query}",
            "Advanced concepts in {query}",
            "Applications of {query}",
            "Benefits and limitations of {query}"
        ]
        
        self.specificity_templates = [
            "{query} examples",
            "{query} use cases",
            "{query} implementation",
            "{query} best practices",
            "{query} algorithms",
            "{query} techniques"
        ]
    
    def enhance_query(self, query: str) -> EnhancedQuery:
        """Generate multiple query variations."""
        enhanced_queries = [query]  # Include original
        
        # Generate variations using different methods
        for method in self.variation_methods:
            if len(enhanced_queries) >= self.num_queries + 1:  # +1 for original
                break
            
            if method == 'paraphrase':
                variations = self._generate_paraphrases(query)
            elif method == 'perspective':
                variations = self._generate_perspectives(query)
            elif method == 'specificity':
                variations = self._generate_specificity_variations(query)
            else:
                continue
            
            enhanced_queries.extend(variations)
        
        # Limit to requested number (plus original)
        enhanced_queries = enhanced_queries[:self.num_queries + 1]
        
        return EnhancedQuery(
            original_query=query,
            enhanced_queries=enhanced_queries,
            expansion_terms=[],
            query_type='multi_query',
            confidence=0.9,
            metadata={'num_variations': len(enhanced_queries) - 1, 'methods': self.variation_methods}
        )
    
    def _generate_paraphrases(self, query: str) -> List[str]:
        """Generate paraphrased versions of the query."""
        paraphrases = []
        
        # Use templates
        for template in random.sample(self.paraphrase_templates, min(2, len(self.paraphrase_templates))):
            paraphrase = template.format(query=query)
            if paraphrase not in paraphrases:
                paraphrases.append(paraphrase)
        
        return paraphrases
    
    def _generate_perspectives(self, query: str) -> List[str]:
        """Generate different perspective variations."""
        perspectives = []
        
        for template in random.sample(self.perspective_templates, min(2, len(self.perspective_templates))):
            perspective = template.format(query=query)
            if perspective not in perspectives:
                perspectives.append(perspective)
        
        return perspectives
    
    def _generate_specificity_variations(self, query: str) -> List[str]:
        """Generate more specific variations."""
        variations = []
        
        for template in random.sample(self.specificity_templates, min(2, len(self.specificity_templates))):
            variation = template.format(query=query)
            if variation not in variations:
                variations.append(variation)
        
        return variations


class QueryRouter(BaseQueryEnhancer):
    """Route queries to appropriate retrieval strategies."""
    
    def __init__(self):
        # Define query patterns and their corresponding strategies
        self.query_patterns = {
            'factual': {
                'patterns': [r'\bwhat is\b', r'\bdefine\b', r'\bwho is\b', r'\bwhen\b', r'\bwhere\b'],
                'strategy': 'precise_retrieval',
                'confidence': 0.9
            },
            'procedural': {
                'patterns': [r'\bhow to\b', r'\bsteps\b', r'\bprocess\b', r'\bmethod\b', r'\bprocedure\b'],
                'strategy': 'sequential_retrieval',
                'confidence': 0.8
            },
            'comparative': {
                'patterns': [r'\bcompare\b', r'\bdifference\b', r'\bvs\b', r'\bbetter\b', r'\badvantages\b'],
                'strategy': 'multi_document_retrieval',
                'confidence': 0.85
            },
            'exploratory': {
                'patterns': [r'\btell me about\b', r'\bexplain\b', r'\boverview\b', r'\bgeneral\b'],
                'strategy': 'broad_retrieval',
                'confidence': 0.7
            },
            'analytical': {
                'patterns': [r'\bwhy\b', r'\bcause\b', r'\breason\b', r'\banalysis\b', r'\bimpact\b'],
                'strategy': 'causal_retrieval',
                'confidence': 0.75
            }
        }
    
    def enhance_query(self, query: str) -> EnhancedQuery:
        """Route query to appropriate strategy."""
        query_lower = query.lower()
        
        # Determine query type based on patterns
        best_match = None
        best_confidence = 0
        
        for query_type, config in self.query_patterns.items():
            match_count = sum(1 for pattern in config['patterns'] 
                            if re.search(pattern, query_lower))
            
            if match_count > 0:
                confidence = config['confidence'] * (match_count / len(config['patterns']))
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = (query_type, config['strategy'])
        
        # Default to exploratory if no clear match
        if best_match is None:
            best_match = ('exploratory', 'broad_retrieval')
            best_confidence = 0.5
        
        query_type, strategy = best_match
        
        # Generate strategy-specific query variations
        enhanced_queries = self._generate_strategy_queries(query, strategy)
        
        return EnhancedQuery(
            original_query=query,
            enhanced_queries=enhanced_queries,
            expansion_terms=[],
            query_type=query_type,
            confidence=best_confidence,
            metadata={'strategy': strategy, 'routing_confidence': best_confidence}
        )
    
    def _generate_strategy_queries(self, query: str, strategy: str) -> List[str]:
        """Generate queries optimized for specific strategy."""
        queries = [query]  # Always include original
        
        if strategy == 'precise_retrieval':
            # Focus on exact terms
            queries.append(f'"{query}"')  # Exact phrase
            queries.append(f"definition of {query}")
        
        elif strategy == 'sequential_retrieval':
            # Add step-related terms
            queries.append(f"{query} steps")
            queries.append(f"how to {query}")
            queries.append(f"{query} process")
        
        elif strategy == 'multi_document_retrieval':
            # Generate comparative queries
            if 'vs' in query or 'versus' in query:
                queries.append(query.replace(' vs ', ' compared to '))
                queries.append(query.replace(' versus ', ' differences between '))
            else:
                queries.append(f"{query} comparison")
                queries.append(f"{query} advantages disadvantages")
        
        elif strategy == 'broad_retrieval':
            # Add general terms
            queries.append(f"{query} overview")
            queries.append(f"introduction to {query}")
            queries.append(f"{query} concepts")
        
        elif strategy == 'causal_retrieval':
            # Focus on causality
            queries.append(f"why {query}")
            queries.append(f"{query} causes")
            queries.append(f"{query} reasons")
        
        return queries


class HypothesisBasedEnhancer(BaseQueryEnhancer):
    """Generate queries based on hypotheses about user intent."""
    
    def __init__(self):
        self.intent_hypotheses = {
            'learning': {
                'indicators': ['learn', 'understand', 'explain', 'tutorial', 'guide'],
                'enhancements': ['basics', 'fundamentals', 'introduction', 'beginner']
            },
            'problem_solving': {
                'indicators': ['error', 'problem', 'issue', 'fix', 'solve', 'troubleshoot'],
                'enhancements': ['solution', 'fix', 'resolve', 'debug', 'troubleshooting']
            },
            'implementation': {
                'indicators': ['implement', 'build', 'create', 'develop', 'code'],
                'enhancements': ['implementation', 'example', 'code', 'tutorial', 'guide']
            },
            'research': {
                'indicators': ['research', 'study', 'analysis', 'investigation', 'survey'],
                'enhancements': ['research', 'study', 'analysis', 'findings', 'results']
            }
        }
    
    def enhance_query(self, query: str) -> EnhancedQuery:
        """Enhance query based on hypothesized user intent."""
        query_lower = query.lower()
        
        # Detect intent
        detected_intents = []
        for intent, config in self.intent_hypotheses.items():
            if any(indicator in query_lower for indicator in config['indicators']):
                detected_intents.append((intent, config))
        
        # Generate enhanced queries based on detected intents
        enhanced_queries = [query]
        expansion_terms = []
        
        for intent, config in detected_intents:
            # Add intent-specific enhancements
            for enhancement in config['enhancements'][:2]:  # Limit to 2 per intent
                if enhancement not in query_lower:
                    enhanced_query = f"{query} {enhancement}"
                    if enhanced_query not in enhanced_queries:
                        enhanced_queries.append(enhanced_query)
                        expansion_terms.append(enhancement)
        
        # If no specific intent detected, use general enhancement
        if not detected_intents:
            enhanced_queries.append(f"{query} information")
            enhanced_queries.append(f"about {query}")
            expansion_terms = ['information', 'about']
        
        primary_intent = detected_intents[0][0] if detected_intents else 'general'
        
        return EnhancedQuery(
            original_query=query,
            enhanced_queries=enhanced_queries,
            expansion_terms=expansion_terms,
            query_type=f'hypothesis_{primary_intent}',
            confidence=0.8 if detected_intents else 0.5,
            metadata={'detected_intents': [intent for intent, _ in detected_intents]}
        )


class CompositeQueryEnhancer:
    """Composite enhancer that combines multiple enhancement methods."""
    
    def __init__(self, enhancers: List[BaseQueryEnhancer] = None):
        if enhancers is None:
            self.enhancers = [
                QueryExpander(),
                MultiQueryGenerator(num_queries=2),
                QueryRouter(),
                HypothesisBasedEnhancer()
            ]
        else:
            self.enhancers = enhancers
    
    def enhance_query(self, query: str, methods: List[str] = None) -> Dict[str, EnhancedQuery]:
        """Apply multiple enhancement methods."""
        results = {}
        
        for enhancer in self.enhancers:
            enhancer_name = enhancer.__class__.__name__
            
            # Skip if specific methods requested and this isn't one of them
            if methods and enhancer_name not in methods:
                continue
            
            try:
                enhanced = enhancer.enhance_query(query)
                results[enhancer_name] = enhanced
            except Exception as e:
                print(f"Error in {enhancer_name}: {e}")
                continue
        
        return results
    
    def get_best_enhancement(self, query: str) -> EnhancedQuery:
        """Get the best enhancement based on confidence scores."""
        enhancements = self.enhance_query(query)
        
        if not enhancements:
            # Fallback to original query
            return EnhancedQuery(
                original_query=query,
                enhanced_queries=[query],
                expansion_terms=[],
                query_type='original',
                confidence=1.0,
                metadata={}
            )
        
        # Find enhancement with highest confidence
        best_enhancement = max(enhancements.values(), key=lambda x: x.confidence)
        return best_enhancement


# Example usage and testing
if __name__ == "__main__":
    # Test different query enhancement methods
    print("Testing Query Enhancement Methods")
    print("=" * 50)
    
    # Sample queries
    test_queries = [
        "machine learning algorithms",
        "how to implement neural networks",
        "what is deep learning",
        "compare supervised and unsupervised learning",
        "why does gradient descent work"
    ]
    
    # Initialize composite enhancer
    enhancer = CompositeQueryEnhancer()
    
    for query in test_queries:
        print(f"\nOriginal Query: '{query}'")
        print("-" * 40)
        
        # Get all enhancements
        enhancements = enhancer.enhance_query(query)
        
        for method_name, enhanced in enhancements.items():
            print(f"\n{method_name}:")
            print(f"  Type: {enhanced.query_type}")
            print(f"  Confidence: {enhanced.confidence:.2f}")
            print(f"  Enhanced Queries ({len(enhanced.enhanced_queries)}):")
            for i, eq in enumerate(enhanced.enhanced_queries[:3]):  # Show first 3
                print(f"    {i+1}. {eq}")
            if enhanced.expansion_terms:
                print(f"  Expansion Terms: {enhanced.expansion_terms[:5]}")  # Show first 5
        
        # Show best enhancement
        best = enhancer.get_best_enhancement(query)
        print(f"\nBest Enhancement: {best.query_type} (confidence: {best.confidence:.2f})")
        print(f"Best Query: {best.enhanced_queries[0] if best.enhanced_queries else query}")
        
        print("=" * 50)
