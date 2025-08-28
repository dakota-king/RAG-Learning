#!/usr/bin/env python3
"""
Chunking Strategy Comparison Demo

This script demonstrates and compares different chunking strategies
for advanced RAG systems, showing their impact on retrieval quality.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking_strategies import (
    FixedSizeChunker, SemanticChunker, SlidingWindowChunker,
    HierarchicalChunker, StructureAwareChunker, ChunkingEvaluator
)
import time


def load_sample_document():
    """Load a sample document for chunking comparison."""
    return """
    # Artificial Intelligence and Machine Learning

    Artificial Intelligence (AI) represents one of the most transformative technologies of our time. 
    It encompasses a broad range of techniques and approaches designed to enable machines to perform 
    tasks that typically require human intelligence.

    ## What is Machine Learning?

    Machine learning is a subset of artificial intelligence that focuses on the development of 
    algorithms that can learn and make decisions from data. Unlike traditional programming, 
    where explicit instructions are provided, machine learning systems improve their performance 
    on a specific task through experience.

    The process of learning begins with observations or data, such as examples, direct experience, 
    or instruction. The goal is to look for patterns in data and make better decisions in the 
    future based on these patterns. This allows computers to learn automatically without human 
    intervention or assistance and adjust actions accordingly.

    ## Types of Machine Learning

    ### Supervised Learning

    Supervised learning uses labeled training data to learn a mapping from inputs to outputs. 
    In this approach, the algorithm learns from input-output pairs, where the correct answer 
    is provided during training. Common examples include classification tasks (predicting 
    categories) and regression tasks (predicting numerical values).

    Examples of supervised learning algorithms include:
    - Linear Regression: Used for predicting continuous values
    - Decision Trees: Used for both classification and regression
    - Support Vector Machines: Effective for high-dimensional data
    - Neural Networks: Powerful for complex pattern recognition

    ### Unsupervised Learning

    Unsupervised learning finds hidden patterns or intrinsic structures in input data without 
    labeled examples. The algorithm must discover patterns on its own, making it particularly 
    useful for exploratory data analysis and discovering unknown patterns.

    Common unsupervised learning techniques include:
    - Clustering: Grouping similar data points together
    - Association Rules: Finding relationships between different items
    - Dimensionality Reduction: Simplifying data while preserving important information
    - Anomaly Detection: Identifying unusual patterns or outliers

    ### Reinforcement Learning

    Reinforcement learning is about training agents to make decisions through interaction with 
    an environment. The agent learns to achieve a goal in an uncertain, potentially complex 
    environment by receiving rewards or penalties for its actions.

    Key components of reinforcement learning include:
    - Agent: The learner or decision maker
    - Environment: The world the agent interacts with
    - Actions: What the agent can do
    - Rewards: Feedback from the environment
    - Policy: The agent's strategy for choosing actions

    ## Deep Learning

    Deep learning is a subset of machine learning that uses neural networks with multiple layers 
    (hence "deep"). These networks can automatically learn representations from data such as 
    images, text, or audio. The key advantage of deep learning is its ability to automatically 
    extract features from raw data.

    ### Neural Networks

    Artificial neural networks are computing systems inspired by biological neural networks. 
    They consist of interconnected nodes (neurons) that process information using a connectionist 
    approach to computation. Each connection has a weight that adjusts as learning proceeds.

    ### Applications of Deep Learning

    Deep learning has revolutionized many fields:
    - Computer Vision: Image recognition, object detection, medical imaging
    - Natural Language Processing: Language translation, sentiment analysis, chatbots
    - Speech Recognition: Voice assistants, transcription services
    - Recommendation Systems: Content suggestions, personalized experiences
    - Autonomous Vehicles: Self-driving cars, navigation systems

    ## Challenges and Considerations

    While AI and machine learning offer tremendous potential, they also present challenges:

    ### Data Quality and Quantity

    Machine learning models are only as good as the data they're trained on. Poor quality data 
    can lead to biased or inaccurate models. Additionally, many algorithms require large amounts 
    of data to perform well.

    ### Interpretability

    Many modern AI systems, particularly deep learning models, are often considered "black boxes" 
    because it's difficult to understand how they make decisions. This lack of interpretability 
    can be problematic in critical applications like healthcare or finance.

    ### Ethical Considerations

    AI systems can perpetuate or amplify existing biases present in training data. Ensuring 
    fairness, accountability, and transparency in AI systems is crucial for their responsible 
    deployment.

    ### Computational Requirements

    Training sophisticated AI models often requires significant computational resources, which 
    can be expensive and have environmental implications due to energy consumption.

    ## Future Directions

    The field of artificial intelligence continues to evolve rapidly. Some promising directions include:

    - Explainable AI: Developing models that can explain their decision-making process
    - Few-shot Learning: Creating systems that can learn from very few examples
    - Transfer Learning: Applying knowledge gained from one task to related tasks
    - Federated Learning: Training models across decentralized data sources
    - Quantum Machine Learning: Leveraging quantum computing for AI applications

    ## Conclusion

    Artificial intelligence and machine learning are transforming industries and creating new 
    possibilities for solving complex problems. As these technologies continue to advance, 
    it's important to consider both their potential benefits and challenges to ensure they 
    are developed and deployed responsibly.

    The future of AI holds great promise, but realizing this potential will require continued 
    research, thoughtful implementation, and careful consideration of ethical implications.
    """


def demonstrate_chunking_strategies():
    """Demonstrate different chunking strategies."""
    print("Advanced RAG: Chunking Strategy Comparison")
    print("=" * 60)
    
    # Load sample document
    document = load_sample_document()
    doc_metadata = {'doc_id': 'ai_ml_guide', 'category': 'educational', 'topic': 'artificial_intelligence'}
    
    print(f"Document length: {len(document)} characters")
    print(f"Document words: {len(document.split())} words")
    print("\n" + "-" * 60)
    
    # Initialize chunking strategies
    strategies = [
        ("Fixed Size (512 chars)", FixedSizeChunker(chunk_size=512, overlap=50)),
        ("Semantic (threshold 0.7)", SemanticChunker(chunk_size=600, similarity_threshold=0.7)),
        ("Sliding Window", SlidingWindowChunker(chunk_size=400, step_size=200)),
        ("Hierarchical", HierarchicalChunker(parent_chunk_size=1000, child_chunk_size=400)),
        ("Structure Aware", StructureAwareChunker(chunk_size=500))
    ]
    
    # Evaluate each strategy
    evaluator = ChunkingEvaluator()
    results = {}
    
    for strategy_name, chunker in strategies:
        print(f"\n{strategy_name}:")
        print("-" * len(strategy_name))
        
        # Time the chunking process
        start_time = time.time()
        chunks = chunker.chunk_text(document, doc_metadata)
        chunk_time = time.time() - start_time
        
        # Evaluate chunking quality
        metrics = evaluator.evaluate_chunking(chunker, document, doc_metadata)
        results[strategy_name] = {**metrics, 'chunk_time': chunk_time, 'chunks': chunks}
        
        print(f"Number of chunks: {metrics['num_chunks']}")
        print(f"Average chunk size: {metrics['avg_chunk_size']:.1f} chars")
        print(f"Size std deviation: {metrics['std_chunk_size']:.1f}")
        print(f"Size range: {metrics['min_chunk_size']} - {metrics['max_chunk_size']}")
        print(f"Compression ratio: {metrics['compression_ratio']:.3f}")
        print(f"Processing time: {chunk_time:.3f}s")
        
        # Show sample chunks
        print("\nSample chunks:")
        for i, chunk in enumerate(chunks[:2]):  # Show first 2 chunks
            preview = chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content
            print(f"  Chunk {i+1}: {preview}")
            print(f"    Type: {chunk.metadata.get('chunk_type', 'unknown')}")
            if hasattr(chunk, 'parent_id') and chunk.parent_id:
                print(f"    Parent: {chunk.parent_id}")
    
    # Comparison summary
    print("\n" + "=" * 60)
    print("CHUNKING STRATEGY COMPARISON SUMMARY")
    print("=" * 60)
    
    comparison_metrics = ['num_chunks', 'avg_chunk_size', 'std_chunk_size', 'compression_ratio', 'chunk_time']
    
    for metric in comparison_metrics:
        print(f"\n{metric.replace('_', ' ').title()}:")
        sorted_results = sorted(results.items(), key=lambda x: x[1][metric])
        
        for strategy_name, metrics in sorted_results:
            value = metrics[metric]
            if metric == 'chunk_time':
                print(f"  {strategy_name}: {value:.3f}s")
            elif metric in ['avg_chunk_size', 'std_chunk_size']:
                print(f"  {strategy_name}: {value:.1f}")
            elif metric == 'compression_ratio':
                print(f"  {strategy_name}: {value:.3f}")
            else:
                print(f"  {strategy_name}: {value}")


def analyze_chunk_quality():
    """Analyze chunk quality for different strategies."""
    print("\n" + "=" * 60)
    print("CHUNK QUALITY ANALYSIS")
    print("=" * 60)
    
    document = load_sample_document()
    doc_metadata = {'doc_id': 'ai_ml_guide'}
    
    # Test different chunk sizes for fixed chunking
    print("\nFixed Size Chunking - Size Impact:")
    chunk_sizes = [256, 512, 1024, 2048]
    
    for size in chunk_sizes:
        chunker = FixedSizeChunker(chunk_size=size, overlap=50)
        chunks = chunker.chunk_text(document, doc_metadata)
        
        # Calculate coherence score (simple heuristic)
        coherence_scores = []
        for chunk in chunks:
            # Count sentence fragments (sentences ending mid-chunk)
            sentences = chunk.content.count('.')
            fragments = 1 if not chunk.content.strip().endswith(('.', '!', '?')) else 0
            coherence = 1 - (fragments / max(sentences, 1))
            coherence_scores.append(coherence)
        
        avg_coherence = sum(coherence_scores) / len(coherence_scores) if coherence_scores else 0
        
        print(f"  Size {size}: {len(chunks)} chunks, avg coherence: {avg_coherence:.3f}")
    
    # Test semantic chunking thresholds
    print("\nSemantic Chunking - Threshold Impact:")
    try:
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
        
        for threshold in thresholds:
            try:
                chunker = SemanticChunker(chunk_size=600, similarity_threshold=threshold)
                chunks = chunker.chunk_text(document, doc_metadata)
                
                avg_size = sum(len(chunk.content) for chunk in chunks) / len(chunks) if chunks else 0
                print(f"  Threshold {threshold}: {len(chunks)} chunks, avg size: {avg_size:.1f}")
                
            except Exception as e:
                print(f"  Threshold {threshold}: Error - {str(e)[:50]}...")
    
    except ImportError:
        print("  Semantic chunking requires sentence-transformers package")


def demonstrate_hierarchical_chunking():
    """Demonstrate hierarchical chunking relationships."""
    print("\n" + "=" * 60)
    print("HIERARCHICAL CHUNKING DEMONSTRATION")
    print("=" * 60)
    
    document = load_sample_document()
    doc_metadata = {'doc_id': 'ai_ml_guide'}
    
    chunker = HierarchicalChunker(parent_chunk_size=1500, child_chunk_size=500)
    chunks = chunker.chunk_text(document, doc_metadata)
    
    # Organize chunks by hierarchy
    parent_chunks = [chunk for chunk in chunks if chunk.level == 0]
    child_chunks = [chunk for chunk in chunks if chunk.level == 1]
    
    print(f"Total chunks: {len(chunks)}")
    print(f"Parent chunks: {len(parent_chunks)}")
    print(f"Child chunks: {len(child_chunks)}")
    
    print("\nHierarchical Structure:")
    for parent in parent_chunks[:3]:  # Show first 3 parents
        print(f"\nParent: {parent.chunk_id}")
        print(f"  Content preview: {parent.content[:100]}...")
        print(f"  Size: {len(parent.content)} chars")
        
        # Find children
        children = [child for child in child_chunks if child.parent_id == parent.chunk_id]
        print(f"  Children ({len(children)}):")
        
        for child in children:
            print(f"    - {child.chunk_id}: {child.content[:50]}...")


if __name__ == "__main__":
    try:
        demonstrate_chunking_strategies()
        analyze_chunk_quality()
        demonstrate_hierarchical_chunking()
        
        print("\n" + "=" * 60)
        print("CHUNKING COMPARISON COMPLETE")
        print("=" * 60)
        print("\nKey Takeaways:")
        print("1. Fixed-size chunking is fast but may break semantic boundaries")
        print("2. Semantic chunking preserves meaning but requires more computation")
        print("3. Sliding window provides overlap but increases storage requirements")
        print("4. Hierarchical chunking enables multi-level retrieval")
        print("5. Structure-aware chunking respects document organization")
        print("\nChoose chunking strategy based on:")
        print("- Document type and structure")
        print("- Query patterns and requirements")
        print("- Performance and storage constraints")
        print("- Retrieval quality needs")
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()
