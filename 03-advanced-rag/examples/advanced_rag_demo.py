#!/usr/bin/env python3
"""
Advanced RAG System Demonstration

This script demonstrates a complete advanced RAG system that combines
multiple techniques: advanced chunking, hybrid search, query enhancement,
context optimization, and comprehensive evaluation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking_strategies import SemanticChunker, HierarchicalChunker, Document, DocumentChunk
from hybrid_search import BM25Retriever, DenseRetriever, HybridRetriever
from query_enhancement import CompositeQueryEnhancer
from context_optimization import HybridContextOptimizer
from evaluation_metrics import RAGEvaluator
import time
import json


class AdvancedRAGSystem:
    """Complete advanced RAG system implementation."""
    
    def __init__(self, 
                 chunking_strategy='semantic',
                 search_method='hybrid',
                 enable_query_enhancement=True,
                 enable_context_optimization=True):
        
        self.chunking_strategy = chunking_strategy
        self.search_method = search_method
        self.enable_query_enhancement = enable_query_enhancement
        self.enable_context_optimization = enable_context_optimization
        
        # Initialize components
        self._initialize_components()
        
        # Storage
        self.documents = {}
        self.chunks = {}
        self.indexed = False
    
    def _initialize_components(self):
        """Initialize RAG system components."""
        print("Initializing Advanced RAG System...")
        
        # Chunking
        if self.chunking_strategy == 'semantic':
            self.chunker = SemanticChunker(chunk_size=600, similarity_threshold=0.7)
        elif self.chunking_strategy == 'hierarchical':
            self.chunker = HierarchicalChunker(parent_chunk_size=1500, child_chunk_size=500)
        else:
            from chunking_strategies import FixedSizeChunker
            self.chunker = FixedSizeChunker(chunk_size=512, overlap=50)
        
        print(f"✓ Chunking: {self.chunking_strategy}")
        
        # Search
        try:
            if self.search_method == 'hybrid':
                self.bm25_retriever = BM25Retriever()
                self.dense_retriever = DenseRetriever()
                self.retriever = HybridRetriever(
                    self.dense_retriever, 
                    self.bm25_retriever, 
                    fusion_method='rrf'
                )
            elif self.search_method == 'dense':
                self.retriever = DenseRetriever()
            else:  # bm25
                self.retriever = BM25Retriever()
            
            print(f"✓ Search: {self.search_method}")
            
        except ImportError:
            print("⚠ Falling back to BM25 (sentence-transformers not available)")
            self.search_method = 'bm25'
            self.retriever = BM25Retriever()
        
        # Query enhancement
        if self.enable_query_enhancement:
            try:
                self.query_enhancer = CompositeQueryEnhancer()
                print("✓ Query enhancement enabled")
            except ImportError:
                print("⚠ Query enhancement disabled (dependencies not available)")
                self.enable_query_enhancement = False
        
        # Context optimization
        if self.enable_context_optimization:
            try:
                self.context_optimizer = HybridContextOptimizer()
                print("✓ Context optimization enabled")
            except ImportError:
                print("⚠ Context optimization disabled (dependencies not available)")
                self.enable_context_optimization = False
        
        # Evaluation
        self.evaluator = RAGEvaluator()
        print("✓ Evaluation system ready")
        
        print("Advanced RAG System initialized successfully!\n")
    
    def add_documents(self, documents):
        """Add documents to the RAG system."""
        print(f"Processing {len(documents)} documents...")
        
        processed_docs = []
        total_chunks = 0
        
        for doc_data in documents:
            # Create document
            doc = Document(
                doc_id=doc_data['id'],
                content=doc_data['content'],
                metadata=doc_data.get('metadata', {})
            )
            
            # Chunk document
            chunks = self.chunker.chunk_text(doc.content, {'doc_id': doc.doc_id, **doc.metadata})
            
            # Convert to DocumentChunk objects
            doc_chunks = []
            for chunk in chunks:
                doc_chunk = DocumentChunk(
                    chunk_id=chunk.chunk_id,
                    content=chunk.content,
                    doc_id=doc.doc_id,
                    start_idx=chunk.start_idx,
                    end_idx=chunk.end_idx,
                    metadata=chunk.metadata
                )
                doc_chunks.append(doc_chunk)
                self.chunks[chunk.chunk_id] = doc_chunk
            
            doc.chunks = doc_chunks
            processed_docs.append(doc)
            self.documents[doc.doc_id] = doc
            total_chunks += len(doc_chunks)
        
        print(f"✓ Created {total_chunks} chunks from {len(documents)} documents")
        
        # Index for retrieval
        self._index_documents(processed_docs)
        
        return processed_docs
    
    def _index_documents(self, documents):
        """Index documents for retrieval."""
        print("Indexing documents for retrieval...")
        
        # Prepare documents for retrieval system
        retrieval_docs = []
        for doc in documents:
            for chunk in doc.chunks:
                retrieval_doc = {
                    'id': chunk.chunk_id,
                    'content': chunk.content,
                    'metadata': {**chunk.metadata, 'doc_id': doc.doc_id}
                }
                retrieval_docs.append(retrieval_doc)
        
        # Index based on search method
        if self.search_method == 'hybrid':
            self.retriever.index_documents(retrieval_docs)
        else:
            self.retriever.index_documents(retrieval_docs)
        
        self.indexed = True
        print(f"✓ Indexed {len(retrieval_docs)} chunks for retrieval")
    
    def query(self, question, top_k=5, max_context_tokens=2048, return_details=False):
        """Process a query through the complete RAG pipeline."""
        if not self.indexed:
            raise ValueError("No documents indexed. Call add_documents() first.")
        
        start_time = time.time()
        pipeline_details = {
            'original_query': question,
            'processing_steps': []
        }
        
        # Step 1: Query Enhancement
        enhanced_query = question
        if self.enable_query_enhancement:
            step_start = time.time()
            
            best_enhancement = self.query_enhancer.get_best_enhancement(question)
            enhanced_query = best_enhancement.enhanced_queries[0] if best_enhancement.enhanced_queries else question
            
            pipeline_details['processing_steps'].append({
                'step': 'query_enhancement',
                'time': time.time() - step_start,
                'details': {
                    'original': question,
                    'enhanced': enhanced_query,
                    'enhancement_type': best_enhancement.query_type,
                    'confidence': best_enhancement.confidence
                }
            })
        
        # Step 2: Retrieval
        step_start = time.time()
        
        retrieval_results = self.retriever.search(enhanced_query, top_k=top_k * 2)  # Retrieve more for optimization
        
        pipeline_details['processing_steps'].append({
            'step': 'retrieval',
            'time': time.time() - step_start,
            'details': {
                'method': self.search_method,
                'query_used': enhanced_query,
                'results_count': len(retrieval_results),
                'top_scores': [r.score for r in retrieval_results[:3]]
            }
        })
        
        # Step 3: Context Optimization
        contexts = [result.content for result in retrieval_results]
        combined_context = '\n\n'.join(contexts)
        
        optimized_context = combined_context
        if self.enable_context_optimization and len(combined_context) > max_context_tokens * 4:  # Only optimize if much larger
            step_start = time.time()
            
            optimization_result = self.context_optimizer.optimize_context(
                combined_context, enhanced_query, max_context_tokens
            )
            optimized_context = optimization_result.optimized_content
            
            pipeline_details['processing_steps'].append({
                'step': 'context_optimization',
                'time': time.time() - step_start,
                'details': {
                    'original_length': len(combined_context),
                    'optimized_length': len(optimized_context),
                    'compression_ratio': optimization_result.compression_ratio,
                    'quality_score': optimization_result.quality_score
                }
            })
        
        # Step 4: Generate Response (Simulated)
        step_start = time.time()
        
        # In a real system, this would use an LLM
        response = self._generate_response(question, optimized_context)
        
        pipeline_details['processing_steps'].append({
            'step': 'response_generation',
            'time': time.time() - step_start,
            'details': {
                'context_length': len(optimized_context),
                'response_length': len(response)
            }
        })
        
        # Calculate total time
        total_time = time.time() - start_time
        pipeline_details['total_time'] = total_time
        
        # Prepare result
        result = {
            'question': question,
            'answer': response,
            'contexts': [r.content for r in retrieval_results[:top_k]],
            'context_sources': [r.doc_id for r in retrieval_results[:top_k]],
            'processing_time': total_time
        }
        
        if return_details:
            result['pipeline_details'] = pipeline_details
            result['retrieval_results'] = retrieval_results[:top_k]
        
        return result
    
    def _generate_response(self, question, context):
        """Generate response based on question and context (simulated)."""
        # This is a simple simulation of response generation
        # In a real system, this would use an LLM like GPT, Claude, etc.
        
        context_words = context.lower().split()
        question_words = question.lower().split()
        
        # Find relevant sentences from context
        sentences = context.split('.')
        relevant_sentences = []
        
        for sentence in sentences:
            sentence_words = sentence.lower().split()
            overlap = len(set(question_words) & set(sentence_words))
            if overlap > 0:
                relevant_sentences.append((sentence.strip(), overlap))
        
        # Sort by relevance and take top sentences
        relevant_sentences.sort(key=lambda x: x[1], reverse=True)
        
        if relevant_sentences:
            # Create response from most relevant sentences
            top_sentences = [sent[0] for sent in relevant_sentences[:3]]
            response = '. '.join(top_sentences)
            
            # Add a conclusion
            if len(response) > 50:
                response += ". This information is based on the available context."
            else:
                response = "Based on the available information, " + response.lower()
        else:
            response = "I don't have enough information in the provided context to answer this question."
        
        return response
    
    def evaluate_response(self, question, answer, contexts, reference_answers=None):
        """Evaluate a RAG response using comprehensive metrics."""
        return self.evaluator.evaluate_complete_rag(
            question=question,
            retrieved_contexts=contexts,
            generated_answer=answer,
            reference_answers=reference_answers
        )
    
    def get_system_stats(self):
        """Get system statistics."""
        return {
            'num_documents': len(self.documents),
            'num_chunks': len(self.chunks),
            'chunking_strategy': self.chunking_strategy,
            'search_method': self.search_method,
            'query_enhancement': self.enable_query_enhancement,
            'context_optimization': self.enable_context_optimization,
            'indexed': self.indexed
        }


def create_demo_documents():
    """Create sample documents for demonstration."""
    return [
        {
            'id': 'ml_basics',
            'content': '''Machine Learning Fundamentals
            
Machine learning is a subset of artificial intelligence (AI) that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.

The process of learning begins with observations or data, such as examples, direct experience, or instruction, in order to look for patterns in data and make better decisions in the future based on the examples that we provide. The primary aim is to allow the computers to learn automatically without human intervention or assistance and adjust actions accordingly.

Types of Machine Learning:
1. Supervised Learning: Uses labeled training data
2. Unsupervised Learning: Finds patterns in unlabeled data
3. Reinforcement Learning: Learns through interaction with environment''',
            'metadata': {'category': 'fundamentals', 'difficulty': 'beginner', 'topic': 'machine_learning'}
        },
        {
            'id': 'deep_learning',
            'content': '''Deep Learning and Neural Networks

Deep learning is a subset of machine learning that uses neural networks with multiple layers (hence "deep") to model and understand complex patterns in data. These neural networks attempt to simulate the behavior of the human brain—albeit far from matching its ability—allowing it to "learn" from large amounts of data.

Key Components:
- Artificial Neural Networks: Computing systems inspired by biological neural networks
- Layers: Input layer, hidden layers, and output layer
- Neurons: Individual processing units that receive inputs and produce outputs
- Weights and Biases: Parameters that are learned during training
- Activation Functions: Functions that determine the output of neurons

Applications:
- Computer Vision: Image recognition, object detection
- Natural Language Processing: Language translation, text generation
- Speech Recognition: Voice assistants, transcription
- Recommendation Systems: Personalized content suggestions''',
            'metadata': {'category': 'advanced', 'difficulty': 'intermediate', 'topic': 'deep_learning'}
        },
        {
            'id': 'nlp_guide',
            'content': '''Natural Language Processing (NLP)

Natural Language Processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret and manipulate human language. NLP draws from many disciplines, including computer science and computational linguistics, in its pursuit to fill the gap between human communication and computer understanding.

Core NLP Tasks:
- Tokenization: Breaking text into words, phrases, symbols
- Part-of-Speech Tagging: Identifying grammatical parts of speech
- Named Entity Recognition: Identifying and classifying named entities
- Sentiment Analysis: Determining emotional tone of text
- Machine Translation: Translating text between languages
- Question Answering: Automatically answering questions posed in natural language

Modern NLP Techniques:
- Word Embeddings: Vector representations of words
- Transformer Models: Attention-based neural network architectures
- Pre-trained Language Models: BERT, GPT, T5
- Transfer Learning: Adapting pre-trained models to specific tasks''',
            'metadata': {'category': 'specialized', 'difficulty': 'intermediate', 'topic': 'nlp'}
        },
        {
            'id': 'computer_vision',
            'content': '''Computer Vision and Image Processing

Computer vision is a field of artificial intelligence that trains computers to interpret and understand the visual world. Using digital images from cameras and videos and deep learning models, machines can accurately identify and classify objects — and then react to what they "see."

Fundamental Concepts:
- Image Representation: Pixels, color spaces, digital formats
- Feature Detection: Edges, corners, textures, shapes
- Object Recognition: Identifying and classifying objects in images
- Image Segmentation: Partitioning images into meaningful regions
- Optical Character Recognition (OCR): Converting images of text into machine-readable text

Deep Learning in Computer Vision:
- Convolutional Neural Networks (CNNs): Specialized for processing grid-like data such as images
- Transfer Learning: Using pre-trained models like ResNet, VGG, Inception
- Object Detection: YOLO, R-CNN, SSD algorithms
- Image Generation: GANs, VAEs for creating new images

Applications:
- Autonomous Vehicles: Object detection, lane recognition, traffic sign identification
- Medical Imaging: Disease diagnosis, medical scan analysis
- Retail: Product recognition, inventory management
- Security: Facial recognition, surveillance systems''',
            'metadata': {'category': 'specialized', 'difficulty': 'intermediate', 'topic': 'computer_vision'}
        },
        {
            'id': 'reinforcement_learning',
            'content': '''Reinforcement Learning

Reinforcement Learning (RL) is an area of machine learning concerned with how intelligent agents ought to take actions in an environment in order to maximize the notion of cumulative reward. Reinforcement learning is one of three basic machine learning paradigms, alongside supervised learning and unsupervised learning.

Key Components:
- Agent: The learner or decision maker
- Environment: Everything the agent interacts with
- State: Current situation of the agent
- Action: What the agent can do
- Reward: Feedback from the environment
- Policy: Strategy that the agent employs to determine actions

Types of RL:
- Model-Free vs Model-Based: Whether the agent learns a model of the environment
- On-Policy vs Off-Policy: Whether the agent learns about the policy it's following
- Value-Based vs Policy-Based: Whether the agent learns values or directly learns the policy

Popular Algorithms:
- Q-Learning: Learning the quality of actions
- Deep Q-Networks (DQN): Combining Q-learning with deep neural networks
- Policy Gradient Methods: Directly optimizing the policy
- Actor-Critic Methods: Combining value-based and policy-based approaches

Applications:
- Game Playing: Chess, Go, video games
- Robotics: Robot control, manipulation tasks
- Finance: Algorithmic trading, portfolio management
- Healthcare: Treatment optimization, drug discovery''',
            'metadata': {'category': 'advanced', 'difficulty': 'advanced', 'topic': 'reinforcement_learning'}
        }
    ]


def demonstrate_basic_usage():
    """Demonstrate basic RAG system usage."""
    print("BASIC ADVANCED RAG USAGE")
    print("=" * 50)
    
    # Initialize system
    rag_system = AdvancedRAGSystem(
        chunking_strategy='semantic',
        search_method='hybrid',
        enable_query_enhancement=True,
        enable_context_optimization=True
    )
    
    # Add documents
    documents = create_demo_documents()
    rag_system.add_documents(documents)
    
    # Test queries
    test_queries = [
        "What is machine learning?",
        "How do neural networks work in deep learning?",
        "What are the applications of computer vision?",
        "Explain reinforcement learning components"
    ]
    
    print(f"\nSystem Stats: {rag_system.get_system_stats()}")
    print("\nTesting queries...")
    
    for query in test_queries:
        print(f"\n" + "-" * 50)
        print(f"Query: {query}")
        print("-" * 50)
        
        result = rag_system.query(query, top_k=3, return_details=True)
        
        print(f"Processing time: {result['processing_time']:.3f}s")
        print(f"\nAnswer:\n{result['answer']}")
        
        print(f"\nSources used:")
        for i, source in enumerate(result['context_sources'], 1):
            print(f"  {i}. {source}")
        
        # Show pipeline details
        if 'pipeline_details' in result:
            print(f"\nPipeline steps:")
            for step in result['pipeline_details']['processing_steps']:
                print(f"  {step['step']}: {step['time']:.3f}s")


def compare_rag_configurations():
    """Compare different RAG system configurations."""
    print("\n" + "=" * 60)
    print("RAG CONFIGURATION COMPARISON")
    print("=" * 60)
    
    documents = create_demo_documents()
    
    # Different configurations to test
    configurations = [
        {
            'name': 'Basic RAG',
            'config': {
                'chunking_strategy': 'fixed',
                'search_method': 'bm25',
                'enable_query_enhancement': False,
                'enable_context_optimization': False
            }
        },
        {
            'name': 'Semantic + Hybrid',
            'config': {
                'chunking_strategy': 'semantic',
                'search_method': 'hybrid',
                'enable_query_enhancement': False,
                'enable_context_optimization': False
            }
        },
        {
            'name': 'Full Advanced',
            'config': {
                'chunking_strategy': 'semantic',
                'search_method': 'hybrid',
                'enable_query_enhancement': True,
                'enable_context_optimization': True
            }
        }
    ]
    
    test_query = "What are the main types of machine learning and their applications?"
    
    results = {}
    
    for config in configurations:
        print(f"\nTesting: {config['name']}")
        print("-" * 30)
        
        try:
            # Initialize system
            rag_system = AdvancedRAGSystem(**config['config'])
            rag_system.add_documents(documents)
            
            # Query
            start_time = time.time()
            result = rag_system.query(test_query, top_k=3)
            total_time = time.time() - start_time
            
            results[config['name']] = {
                'time': total_time,
                'answer_length': len(result['answer']),
                'num_sources': len(result['context_sources']),
                'answer': result['answer'][:200] + "..." if len(result['answer']) > 200 else result['answer']
            }
            
            print(f"  Time: {total_time:.3f}s")
            print(f"  Answer length: {len(result['answer'])} chars")
            print(f"  Sources: {len(result['context_sources'])}")
            print(f"  Preview: {result['answer'][:100]}...")
            
        except Exception as e:
            print(f"  Error: {e}")
            results[config['name']] = {'error': str(e)}
    
    # Summary comparison
    print(f"\n" + "=" * 40)
    print("COMPARISON SUMMARY")
    print("=" * 40)
    
    for name, result in results.items():
        if 'error' not in result:
            print(f"\n{name}:")
            print(f"  Processing time: {result['time']:.3f}s")
            print(f"  Answer quality: {result['answer_length']} chars")
            print(f"  Sources used: {result['num_sources']}")


def demonstrate_evaluation():
    """Demonstrate RAG evaluation capabilities."""
    print("\n" + "=" * 60)
    print("RAG EVALUATION DEMONSTRATION")
    print("=" * 60)
    
    # Initialize system
    rag_system = AdvancedRAGSystem(
        chunking_strategy='semantic',
        search_method='hybrid',
        enable_query_enhancement=True,
        enable_context_optimization=True
    )
    
    documents = create_demo_documents()
    rag_system.add_documents(documents)
    
    # Test with evaluation
    question = "What is deep learning and how does it work?"
    reference_answers = [
        "Deep learning is a subset of machine learning that uses neural networks with multiple layers to model complex patterns in data. It works by automatically learning hierarchical representations through interconnected neurons with weights and biases.",
        "Deep learning uses multi-layered neural networks to learn complex patterns from data, simulating brain-like processing to automatically extract features and make predictions."
    ]
    
    print(f"Question: {question}")
    print("-" * 50)
    
    # Get RAG response
    result = rag_system.query(question, top_k=5)
    
    print(f"Generated Answer:\n{result['answer']}")
    
    # Evaluate response
    evaluation = rag_system.evaluate_response(
        question=question,
        answer=result['answer'],
        contexts=result['contexts'],
        reference_answers=reference_answers
    )
    
    print(f"\nEvaluation Results:")
    print(f"Overall Score: {evaluation.overall_score:.3f}")
    
    print(f"\nRetrieval Metrics:")
    for metric_name, metric_result in evaluation.retrieval_metrics.items():
        print(f"  {metric_name}: {metric_result.score:.3f}")
    
    print(f"\nGeneration Metrics:")
    for metric_name, metric_result in evaluation.generation_metrics.items():
        print(f"  {metric_name}: {metric_result.score:.3f}")
    
    print(f"\nEnd-to-End Metrics:")
    for metric_name, metric_result in evaluation.end_to_end_metrics.items():
        print(f"  {metric_name}: {metric_result.score:.3f}")


def interactive_demo():
    """Interactive demonstration of the RAG system."""
    print("\n" + "=" * 60)
    print("INTERACTIVE RAG DEMONSTRATION")
    print("=" * 60)
    
    # Initialize system
    rag_system = AdvancedRAGSystem(
        chunking_strategy='semantic',
        search_method='hybrid',
        enable_query_enhancement=True,
        enable_context_optimization=True
    )
    
    documents = create_demo_documents()
    rag_system.add_documents(documents)
    
    print(f"\nAdvanced RAG system ready!")
    print(f"Loaded {len(documents)} documents with {rag_system.get_system_stats()['num_chunks']} chunks")
    print("\nYou can ask questions about:")
    print("- Machine learning fundamentals")
    print("- Deep learning and neural networks")
    print("- Natural language processing")
    print("- Computer vision")
    print("- Reinforcement learning")
    print("\nType 'quit' to exit, 'stats' for system information")
    
    while True:
        try:
            query = input("\nYour question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            elif query.lower() == 'stats':
                stats = rag_system.get_system_stats()
                print(f"\nSystem Statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
                continue
            elif not query:
                continue
            
            print(f"\nProcessing query: {query}")
            print("-" * 50)
            
            result = rag_system.query(query, top_k=3, return_details=True)
            
            print(f"Answer ({result['processing_time']:.2f}s):")
            print(result['answer'])
            
            print(f"\nSources:")
            for i, source in enumerate(result['context_sources'], 1):
                print(f"  {i}. {source}")
            
            # Show pipeline details if available
            if 'pipeline_details' in result:
                print(f"\nProcessing pipeline:")
                for step in result['pipeline_details']['processing_steps']:
                    print(f"  {step['step']}: {step['time']:.3f}s")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error processing query: {e}")
    
    print("\nThank you for using the Advanced RAG system!")


if __name__ == "__main__":
    try:
        print("Advanced RAG System Demonstration")
        print("=" * 60)
        
        demonstrate_basic_usage()
        compare_rag_configurations()
        demonstrate_evaluation()
        
        # Ask if user wants interactive demo
        try:
            response = input("\nWould you like to try the interactive demo? (y/n): ").strip().lower()
            if response in ['y', 'yes']:
                interactive_demo()
        except (EOFError, KeyboardInterrupt):
            pass
        
        print("\n" + "=" * 60)
        print("ADVANCED RAG DEMO COMPLETE")
        print("=" * 60)
        print("\nKey Features Demonstrated:")
        print("1. Advanced chunking strategies (semantic, hierarchical)")
        print("2. Hybrid search combining dense and sparse retrieval")
        print("3. Query enhancement for improved retrieval")
        print("4. Context optimization for token efficiency")
        print("5. Comprehensive evaluation metrics")
        print("6. Modular, configurable system architecture")
        
        print("\nNext Steps:")
        print("- Integrate with real LLM for generation")
        print("- Add more sophisticated evaluation")
        print("- Implement caching and optimization")
        print("- Add support for more document formats")
        print("- Deploy as a web service or API")
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()
