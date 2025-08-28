#!/usr/bin/env python3
"""
Hybrid Search Demonstration

This script demonstrates hybrid search techniques that combine dense and sparse
retrieval methods for improved search quality in RAG systems.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_search import BM25Retriever, DenseRetriever, HybridRetriever, RerankerModel
import time
import random


def create_sample_documents():
    """Create a sample document collection for testing."""
    documents = [
        {
            'id': 'doc_001',
            'content': 'Machine learning is a subset of artificial intelligence that enables computers to learn and make decisions from data without being explicitly programmed. It uses algorithms to identify patterns in data and make predictions or decisions.',
            'metadata': {'category': 'AI_Basics', 'difficulty': 'beginner', 'topic': 'machine_learning'}
        },
        {
            'id': 'doc_002',
            'content': 'Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data. These networks can automatically learn hierarchical representations of data, making them particularly effective for tasks like image recognition and natural language processing.',
            'metadata': {'category': 'Deep_Learning', 'difficulty': 'intermediate', 'topic': 'neural_networks'}
        },
        {
            'id': 'doc_003',
            'content': 'Natural language processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret, and manipulate human language. NLP combines computational linguistics with statistical and machine learning techniques.',
            'metadata': {'category': 'NLP', 'difficulty': 'intermediate', 'topic': 'language_processing'}
        },
        {
            'id': 'doc_004',
            'content': 'Computer vision enables machines to interpret and understand visual information from the world. It uses techniques from machine learning and deep learning to analyze images and videos, identifying objects, faces, and patterns.',
            'metadata': {'category': 'Computer_Vision', 'difficulty': 'intermediate', 'topic': 'image_processing'}
        },
        {
            'id': 'doc_005',
            'content': 'Reinforcement learning is a type of machine learning where agents learn to make decisions by interacting with an environment. The agent receives rewards or penalties for its actions and learns to maximize cumulative reward over time.',
            'metadata': {'category': 'Reinforcement_Learning', 'difficulty': 'advanced', 'topic': 'decision_making'}
        },
        {
            'id': 'doc_006',
            'content': 'Supervised learning algorithms learn from labeled training data to make predictions on new, unseen data. Common supervised learning tasks include classification (predicting categories) and regression (predicting continuous values).',
            'metadata': {'category': 'Supervised_Learning', 'difficulty': 'beginner', 'topic': 'prediction'}
        },
        {
            'id': 'doc_007',
            'content': 'Unsupervised learning finds hidden patterns in data without labeled examples. Techniques include clustering (grouping similar data points), dimensionality reduction, and anomaly detection.',
            'metadata': {'category': 'Unsupervised_Learning', 'difficulty': 'intermediate', 'topic': 'pattern_discovery'}
        },
        {
            'id': 'doc_008',
            'content': 'Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes (neurons) that process information. Each connection has a weight that adjusts during learning.',
            'metadata': {'category': 'Neural_Networks', 'difficulty': 'intermediate', 'topic': 'network_architecture'}
        },
        {
            'id': 'doc_009',
            'content': 'Feature engineering is the process of selecting, modifying, or creating features from raw data to improve machine learning model performance. Good features can significantly impact model accuracy and interpretability.',
            'metadata': {'category': 'Feature_Engineering', 'difficulty': 'intermediate', 'topic': 'data_preprocessing'}
        },
        {
            'id': 'doc_010',
            'content': 'Cross-validation is a technique used to assess how well a machine learning model will generalize to independent data. It involves partitioning data into subsets, training on some subsets, and validating on others.',
            'metadata': {'category': 'Model_Validation', 'difficulty': 'intermediate', 'topic': 'evaluation'}
        },
        {
            'id': 'doc_011',
            'content': 'Gradient descent is an optimization algorithm used to minimize the cost function in machine learning models. It iteratively adjusts model parameters in the direction of steepest descent of the cost function.',
            'metadata': {'category': 'Optimization', 'difficulty': 'advanced', 'topic': 'algorithms'}
        },
        {
            'id': 'doc_012',
            'content': 'Overfitting occurs when a machine learning model learns the training data too well, including noise and irrelevant patterns. This results in poor performance on new, unseen data.',
            'metadata': {'category': 'Model_Problems', 'difficulty': 'beginner', 'topic': 'generalization'}
        }
    ]
    
    return documents


def demonstrate_individual_retrievers():
    """Demonstrate individual retrieval methods."""
    print("INDIVIDUAL RETRIEVAL METHODS")
    print("=" * 50)
    
    documents = create_sample_documents()
    test_queries = [
        "neural networks and deep learning",
        "supervised learning with labeled data",
        "natural language processing techniques",
        "computer vision for image analysis"
    ]
    
    # Initialize retrievers
    print("Initializing retrievers...")
    bm25 = BM25Retriever(k1=1.2, b=0.75)
    bm25.index_documents(documents)
    
    try:
        dense = DenseRetriever()
        dense.index_documents(documents)
        dense_available = True
        print("✓ Dense retriever initialized")
    except ImportError:
        dense_available = False
        print("✗ Dense retriever not available (requires sentence-transformers)")
    
    print("✓ BM25 retriever initialized")
    
    for query in test_queries:
        print(f"\n" + "-" * 50)
        print(f"Query: '{query}'")
        print("-" * 50)
        
        # BM25 Results
        start_time = time.time()
        bm25_results = bm25.search(query, top_k=5)
        bm25_time = time.time() - start_time
        
        print(f"\nBM25 Results ({bm25_time:.3f}s):")
        for i, result in enumerate(bm25_results, 1):
            print(f"  {i}. {result.doc_id} (score: {result.score:.3f})")
            print(f"     {result.content[:80]}...")
        
        if dense_available:
            # Dense Results
            start_time = time.time()
            dense_results = dense.search(query, top_k=5)
            dense_time = time.time() - start_time
            
            print(f"\nDense Results ({dense_time:.3f}s):")
            for i, result in enumerate(dense_results, 1):
                print(f"  {i}. {result.doc_id} (score: {result.score:.3f})")
                print(f"     {result.content[:80]}...")


def demonstrate_hybrid_search():
    """Demonstrate hybrid search with different fusion methods."""
    print("\n" + "=" * 60)
    print("HYBRID SEARCH DEMONSTRATION")
    print("=" * 60)
    
    documents = create_sample_documents()
    
    try:
        # Initialize retrievers
        bm25 = BM25Retriever()
        dense = DenseRetriever()
        
        # Initialize hybrid retrievers with different fusion methods
        hybrid_rrf = HybridRetriever(dense, bm25, fusion_method='rrf', rrf_k=60)
        hybrid_weighted = HybridRetriever(dense, bm25, fusion_method='weighted', 
                                        dense_weight=0.7, sparse_weight=0.3)
        hybrid_interleave = HybridRetriever(dense, bm25, fusion_method='interleave')
        
        # Index documents
        for retriever in [hybrid_rrf, hybrid_weighted, hybrid_interleave]:
            retriever.index_documents(documents)
        
        test_queries = [
            "deep neural networks for pattern recognition",
            "unsupervised clustering techniques",
            "reinforcement learning decision making"
        ]
        
        for query in test_queries:
            print(f"\n" + "-" * 50)
            print(f"Query: '{query}'")
            print("-" * 50)
            
            # Test different fusion methods
            fusion_methods = [
                ("Reciprocal Rank Fusion", hybrid_rrf),
                ("Weighted Fusion", hybrid_weighted),
                ("Interleave Fusion", hybrid_interleave)
            ]
            
            for method_name, retriever in fusion_methods:
                start_time = time.time()
                results = retriever.search(query, top_k=5)
                search_time = time.time() - start_time
                
                print(f"\n{method_name} ({search_time:.3f}s):")
                for i, result in enumerate(results, 1):
                    print(f"  {i}. {result.doc_id} (score: {result.score:.3f})")
                    
                    # Show fusion details if available
                    if 'dense_score' in result.metadata:
                        dense_score = result.metadata.get('dense_score', 0)
                        sparse_score = result.metadata.get('sparse_score', 0)
                        print(f"     Dense: {dense_score:.3f}, Sparse: {sparse_score:.3f}")
                    
                    print(f"     {result.content[:60]}...")
    
    except ImportError:
        print("Hybrid search requires sentence-transformers package")
        print("Install with: pip install sentence-transformers")


def demonstrate_reranking():
    """Demonstrate reranking for improved results."""
    print("\n" + "=" * 60)
    print("RERANKING DEMONSTRATION")
    print("=" * 60)
    
    documents = create_sample_documents()
    
    try:
        # Initialize hybrid retriever
        bm25 = BM25Retriever()
        dense = DenseRetriever()
        hybrid = HybridRetriever(dense, bm25, fusion_method='rrf')
        hybrid.index_documents(documents)
        
        # Initialize reranker
        reranker = RerankerModel(method='similarity')
        
        query = "machine learning algorithms for classification tasks"
        
        print(f"Query: '{query}'")
        print("-" * 50)
        
        # Get initial results
        initial_results = hybrid.search(query, top_k=8)
        
        print("Initial Hybrid Results:")
        for i, result in enumerate(initial_results, 1):
            print(f"  {i}. {result.doc_id} (score: {result.score:.3f})")
            print(f"     {result.content[:70]}...")
        
        # Apply reranking
        reranked_results = reranker.rerank(query, initial_results, top_k=5)
        
        print("\nAfter Reranking:")
        for i, result in enumerate(reranked_results, 1):
            rerank_score = result.metadata.get('rerank_score', 0)
            print(f"  {i}. {result.doc_id} (final: {result.score:.3f}, rerank: {rerank_score:.3f})")
            print(f"     {result.content[:70]}...")
    
    except ImportError:
        print("Reranking demo requires sentence-transformers package")


def analyze_search_performance():
    """Analyze performance characteristics of different search methods."""
    print("\n" + "=" * 60)
    print("SEARCH PERFORMANCE ANALYSIS")
    print("=" * 60)
    
    # Create larger document set for performance testing
    base_documents = create_sample_documents()
    
    # Duplicate and modify documents to create larger dataset
    large_documents = []
    for i in range(5):  # 5x multiplication
        for doc in base_documents:
            new_doc = doc.copy()
            new_doc['id'] = f"{doc['id']}_copy_{i}"
            # Slightly modify content to create variety
            new_doc['content'] = doc['content'] + f" Additional context for copy {i}."
            large_documents.append(new_doc)
    
    print(f"Testing with {len(large_documents)} documents")
    
    # Initialize retrievers
    bm25 = BM25Retriever()
    
    # Measure indexing time
    print("\nIndexing Performance:")
    start_time = time.time()
    bm25.index_documents(large_documents)
    bm25_index_time = time.time() - start_time
    print(f"BM25 indexing: {bm25_index_time:.3f}s")
    
    try:
        dense = DenseRetriever()
        start_time = time.time()
        dense.index_documents(large_documents)
        dense_index_time = time.time() - start_time
        print(f"Dense indexing: {dense_index_time:.3f}s")
        
        # Initialize hybrid
        hybrid = HybridRetriever(dense, bm25, fusion_method='rrf')
        hybrid.index_documents(large_documents)
        
        dense_available = True
    except ImportError:
        dense_available = False
        print("Dense indexing: Not available")
    
    # Measure search performance
    test_queries = [
        "neural networks",
        "supervised learning",
        "computer vision",
        "reinforcement learning",
        "natural language processing"
    ]
    
    print("\nSearch Performance (average over 5 queries):")
    
    # BM25 performance
    bm25_times = []
    for query in test_queries:
        start_time = time.time()
        bm25.search(query, top_k=10)
        bm25_times.append(time.time() - start_time)
    
    avg_bm25_time = sum(bm25_times) / len(bm25_times)
    print(f"BM25 search: {avg_bm25_time:.4f}s")
    
    if dense_available:
        # Dense performance
        dense_times = []
        for query in test_queries:
            start_time = time.time()
            dense.search(query, top_k=10)
            dense_times.append(time.time() - start_time)
        
        avg_dense_time = sum(dense_times) / len(dense_times)
        print(f"Dense search: {avg_dense_time:.4f}s")
        
        # Hybrid performance
        hybrid_times = []
        for query in test_queries:
            start_time = time.time()
            hybrid.search(query, top_k=10)
            hybrid_times.append(time.time() - start_time)
        
        avg_hybrid_time = sum(hybrid_times) / len(hybrid_times)
        print(f"Hybrid search: {avg_hybrid_time:.4f}s")
        
        # Performance comparison
        print(f"\nPerformance Ratios:")
        print(f"Dense vs BM25: {avg_dense_time / avg_bm25_time:.1f}x slower")
        print(f"Hybrid vs BM25: {avg_hybrid_time / avg_bm25_time:.1f}x slower")


def demonstrate_query_analysis():
    """Analyze how different query types perform with different methods."""
    print("\n" + "=" * 60)
    print("QUERY TYPE ANALYSIS")
    print("=" * 60)
    
    documents = create_sample_documents()
    
    # Initialize retrievers
    bm25 = BM25Retriever()
    bm25.index_documents(documents)
    
    try:
        dense = DenseRetriever()
        dense.index_documents(documents)
        hybrid = HybridRetriever(dense, bm25, fusion_method='rrf')
        hybrid.index_documents(documents)
        dense_available = True
    except ImportError:
        dense_available = False
    
    # Different query types
    query_types = {
        "Exact Terms": [
            "machine learning",
            "neural networks",
            "supervised learning"
        ],
        "Conceptual": [
            "learning from data without labels",
            "computer understanding of images",
            "algorithms that improve with experience"
        ],
        "Complex": [
            "how do neural networks learn hierarchical representations",
            "what is the difference between supervised and unsupervised learning",
            "why is feature engineering important for model performance"
        ]
    }
    
    for query_type, queries in query_types.items():
        print(f"\n{query_type} Queries:")
        print("-" * 30)
        
        for query in queries:
            print(f"\nQuery: '{query}'")
            
            # BM25 results
            bm25_results = bm25.search(query, top_k=3)
            bm25_scores = [r.score for r in bm25_results]
            avg_bm25 = sum(bm25_scores) / len(bm25_scores) if bm25_scores else 0
            
            print(f"  BM25 avg score: {avg_bm25:.3f}")
            
            if dense_available:
                # Dense results
                dense_results = dense.search(query, top_k=3)
                dense_scores = [r.score for r in dense_results]
                avg_dense = sum(dense_scores) / len(dense_scores) if dense_scores else 0
                
                # Hybrid results
                hybrid_results = hybrid.search(query, top_k=3)
                hybrid_scores = [r.score for r in hybrid_results]
                avg_hybrid = sum(hybrid_scores) / len(hybrid_scores) if hybrid_scores else 0
                
                print(f"  Dense avg score: {avg_dense:.3f}")
                print(f"  Hybrid avg score: {avg_hybrid:.3f}")
                
                # Show best performing method
                best_method = max([
                    ("BM25", avg_bm25),
                    ("Dense", avg_dense),
                    ("Hybrid", avg_hybrid)
                ], key=lambda x: x[1])
                
                print(f"  Best method: {best_method[0]} ({best_method[1]:.3f})")


if __name__ == "__main__":
    try:
        print("Advanced RAG: Hybrid Search Demonstration")
        print("=" * 60)
        
        demonstrate_individual_retrievers()
        demonstrate_hybrid_search()
        demonstrate_reranking()
        analyze_search_performance()
        demonstrate_query_analysis()
        
        print("\n" + "=" * 60)
        print("HYBRID SEARCH DEMO COMPLETE")
        print("=" * 60)
        print("\nKey Insights:")
        print("1. BM25 excels at exact keyword matching")
        print("2. Dense retrieval captures semantic similarity")
        print("3. Hybrid methods combine strengths of both approaches")
        print("4. RRF fusion often provides balanced results")
        print("5. Reranking can improve final result quality")
        print("6. Query type influences optimal retrieval method")
        
        print("\nRecommendations:")
        print("- Use hybrid search for general-purpose retrieval")
        print("- Consider query analysis for dynamic method selection")
        print("- Implement reranking for critical applications")
        print("- Monitor performance vs. quality trade-offs")
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()
