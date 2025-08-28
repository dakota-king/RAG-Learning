"""
Interactive RAG system demo with command-line interface
"""

import os
import sys
from pathlib import Path
from typing import Optional

from basic_rag import create_rag_system, RAGSystem
from config import get_config, CONFIGS


class InteractiveRAGDemo:
    """
    Interactive command-line interface for RAG system
    """
    
    def __init__(self):
        self.rag_system: Optional[RAGSystem] = None
        self.current_config = "default"
        
    def run(self):
        """Run the interactive demo"""
        print("🎭 Welcome to the Interactive RAG Demo!")
        print("="*50)
        
        self.show_help()
        
        while True:
            try:
                command = input("\n🤖 RAG> ").strip().lower()
                
                if command in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                elif command in ['help', 'h', '?']:
                    self.show_help()
                elif command.startswith('init'):
                    self.handle_init(command)
                elif command.startswith('config'):
                    self.handle_config(command)
                elif command.startswith('add'):
                    self.handle_add_documents(command)
                elif command.startswith('query') or command.startswith('q '):
                    self.handle_query(command)
                elif command == 'stats':
                    self.show_stats()
                elif command == 'reset':
                    self.handle_reset()
                elif command.startswith('load'):
                    self.handle_load_examples()
                else:
                    print("❓ Unknown command. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def show_help(self):
        """Show available commands"""
        print("\n📋 Available Commands:")
        print("  init [config]     - Initialize RAG system (default: 'default')")
        print("  config [name]     - Show or change configuration")
        print("  add <path>        - Add documents from file or directory")
        print("  load examples     - Load example documents")
        print("  query <question>  - Ask a question")
        print("  q <question>      - Short form of query")
        print("  stats             - Show system statistics")
        print("  reset             - Reset the system")
        print("  help              - Show this help message")
        print("  quit              - Exit the demo")
        
        print("\n🔧 Available Configurations:")
        for name, config in CONFIGS.items():
            print(f"  {name:12} - {config.embedding.model_name} + {config.generation.model_name}")
    
    def handle_init(self, command: str):
        """Initialize RAG system"""
        parts = command.split()
        config_name = parts[1] if len(parts) > 1 else "default"
        
        if config_name not in CONFIGS:
            print(f"❌ Unknown configuration: {config_name}")
            print(f"Available: {', '.join(CONFIGS.keys())}")
            return
        
        print(f"🚀 Initializing RAG system with '{config_name}' configuration...")
        try:
            self.rag_system = create_rag_system(config_name)
            self.current_config = config_name
            print(f"✅ RAG system initialized successfully!")
        except Exception as e:
            print(f"❌ Failed to initialize RAG system: {e}")
            self.rag_system = None
    
    def handle_config(self, command: str):
        """Handle configuration commands"""
        parts = command.split()
        
        if len(parts) == 1:
            # Show current configuration
            if self.rag_system:
                print(f"\n🔧 Current Configuration: {self.current_config}")
                from config import print_config
                print_config(self.rag_system.config)
            else:
                print("❌ No RAG system initialized. Use 'init' first.")
        else:
            # Change configuration
            config_name = parts[1]
            if config_name not in CONFIGS:
                print(f"❌ Unknown configuration: {config_name}")
                return
            
            print(f"🔄 Switching to '{config_name}' configuration...")
            self.handle_init(f"init {config_name}")
    
    def handle_add_documents(self, command: str):
        """Add documents to the RAG system"""
        if not self.rag_system:
            print("❌ No RAG system initialized. Use 'init' first.")
            return
        
        parts = command.split(maxsplit=1)
        if len(parts) < 2:
            print("❌ Please specify a file or directory path.")
            print("   Example: add /path/to/documents")
            return
        
        doc_path = parts[1].strip()
        
        if not Path(doc_path).exists():
            print(f"❌ Path does not exist: {doc_path}")
            return
        
        try:
            stats = self.rag_system.add_documents(doc_path)
            print(f"📊 Ingestion Results:")
            print(f"  Status: {stats['status']}")
            print(f"  Chunks processed: {stats['chunks_processed']}")
            print(f"  Documents added: {stats['documents_added']}")
            print(f"  Processing time: {stats['processing_time']}s")
        except Exception as e:
            print(f"❌ Failed to add documents: {e}")
    
    def handle_query(self, command: str):
        """Handle query commands"""
        if not self.rag_system:
            print("❌ No RAG system initialized. Use 'init' first.")
            return
        
        # Extract question
        if command.startswith('query'):
            parts = command.split(maxsplit=1)
            if len(parts) < 2:
                print("❌ Please provide a question.")
                print("   Example: query What is machine learning?")
                return
            question = parts[1]
        else:  # command starts with 'q '
            question = command[2:].strip()
            if not question:
                print("❌ Please provide a question.")
                return
        
        print(f"🤔 Thinking...")
        try:
            result = self.rag_system.query(question)
            
            print(f"\n💡 Answer:")
            print(f"   {result['answer']}")
            
            print(f"\n📊 Query Stats:")
            print(f"   Confidence: {result['confidence']:.1%}")
            print(f"   Documents used: {result['documents_used']}")
            print(f"   Response time: {result['retrieval_time']}s")
            
            if result['sources'] and input("\n🔍 Show sources? (y/N): ").lower().startswith('y'):
                print(f"\n📚 Sources:")
                for i, source in enumerate(result['sources'][:3], 1):
                    print(f"   {i}. Similarity: {source['similarity']:.3f}")
                    print(f"      Text: {source['text'][:200]}...")
                    print(f"      Source: {source['metadata'].get('source', 'Unknown')}")
                    print()
                    
        except Exception as e:
            print(f"❌ Query failed: {e}")
    
    def show_stats(self):
        """Show system statistics"""
        if not self.rag_system:
            print("❌ No RAG system initialized. Use 'init' first.")
            return
        
        try:
            stats = self.rag_system.get_system_stats()
            
            print(f"\n📊 RAG System Statistics:")
            print(f"   Configuration: {self.current_config}")
            print(f"   LLM Type: {stats['llm_type']}")
            
            if 'vector_store' in stats:
                vs_stats = stats['vector_store']
                print(f"\n🗄️  Vector Store:")
                print(f"   Collection: {vs_stats.get('collection_name', 'Unknown')}")
                print(f"   Documents: {vs_stats.get('document_count', 0)}")
                
            if 'embeddings' in stats:
                emb_stats = stats['embeddings']
                print(f"\n🔢 Embeddings:")
                print(f"   Model: {emb_stats.get('model_name', 'Unknown')}")
                print(f"   Cached: {emb_stats.get('cached_embeddings', 0)}")
                print(f"   Dimension: {emb_stats.get('dimension', 'Unknown')}")
                
        except Exception as e:
            print(f"❌ Failed to get stats: {e}")
    
    def handle_reset(self):
        """Reset the RAG system"""
        if not self.rag_system:
            print("❌ No RAG system initialized.")
            return
        
        confirm = input("⚠️  Are you sure you want to reset the system? (y/N): ")
        if confirm.lower().startswith('y'):
            try:
                self.rag_system.reset_system()
                print("✅ System reset complete!")
            except Exception as e:
                print(f"❌ Reset failed: {e}")
        else:
            print("❌ Reset cancelled.")
    
    def handle_load_examples(self):
        """Load example documents"""
        if not self.rag_system:
            print("❌ No RAG system initialized. Use 'init' first.")
            return
        
        print("📚 Loading example documents...")
        
        # Create example documents
        example_docs = [
            {
                "text": """
                Machine Learning (ML) is a branch of artificial intelligence that uses statistical 
                techniques to give computer systems the ability to "learn" from data, without being 
                explicitly programmed. The name machine learning was coined in 1959 by Arthur Samuel. 
                Machine learning explores the study and construction of algorithms that can learn from 
                and make predictions on data.
                """,
                "metadata": {"topic": "Machine Learning", "source": "ML_basics", "type": "definition"}
            },
            {
                "text": """
                Deep Learning is part of a broader family of machine learning methods based on 
                artificial neural networks. Learning can be supervised, semi-supervised or unsupervised. 
                Deep learning architectures such as deep neural networks, deep belief networks, 
                recurrent neural networks and convolutional neural networks have been applied to 
                fields including computer vision, speech recognition, natural language processing, 
                and bioinformatics.
                """,
                "metadata": {"topic": "Deep Learning", "source": "DL_overview", "type": "definition"}
            },
            {
                "text": """
                Natural Language Processing (NLP) is a subfield of linguistics, computer science, 
                and artificial intelligence concerned with the interactions between computers and 
                human language. NLP combines computational linguistics with statistical, machine 
                learning, and deep learning models. These technologies enable computers to process 
                and analyze large amounts of natural language data.
                """,
                "metadata": {"topic": "NLP", "source": "NLP_intro", "type": "definition"}
            },
            {
                "text": """
                Retrieval-Augmented Generation (RAG) is a technique that combines retrieval-based 
                and generative approaches to improve the quality of text generation. RAG first 
                retrieves relevant documents from a knowledge base, then uses this retrieved 
                information to generate more accurate and informative responses. This approach 
                helps reduce hallucination and provides more factual, up-to-date information.
                """,
                "metadata": {"topic": "RAG", "source": "RAG_explanation", "type": "definition"}
            },
            {
                "text": """
                Vector databases are specialized databases designed to store and query high-dimensional 
                vectors efficiently. They are essential for applications involving machine learning, 
                particularly for similarity search, recommendation systems, and retrieval-augmented 
                generation. Popular vector databases include Chroma, Pinecone, Weaviate, and FAISS.
                """,
                "metadata": {"topic": "Vector Databases", "source": "VectorDB_guide", "type": "definition"}
            }
        ]
        
        try:
            # Process documents
            all_chunks = []
            for doc in example_docs:
                chunks = self.rag_system.document_processor.process_text(
                    doc["text"], 
                    doc["metadata"]
                )
                all_chunks.extend(chunks)
            
            # Add to system
            enriched_chunks = self.rag_system.embedding_manager.generate_chunk_embeddings(all_chunks)
            self.rag_system.vector_store.add_documents(enriched_chunks)
            
            print(f"✅ Loaded {len(example_docs)} example documents ({len(all_chunks)} chunks)")
            print("💡 Try asking: 'What is machine learning?' or 'How does RAG work?'")
            
        except Exception as e:
            print(f"❌ Failed to load examples: {e}")


def main():
    """Main entry point"""
    # Check if we're in the right directory
    if not Path("config.py").exists():
        print("❌ Please run this script from the 02-implementation directory")
        print("   cd 02-implementation")
        print("   python interactive_demo.py")
        return
    
    # Set up environment
    print("🔧 Setting up environment...")
    
    # Check for API keys
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
    
    if not (has_openai or has_anthropic):
        print("⚠️  Warning: No API keys found.")
        print("   Set OPENAI_API_KEY or ANTHROPIC_API_KEY for full functionality.")
        print("   Demo will work with mock responses.")
    
    # Start interactive demo
    demo = InteractiveRAGDemo()
    demo.run()


if __name__ == "__main__":
    main()
