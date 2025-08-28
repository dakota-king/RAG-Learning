"""
Complete RAG (Retrieval-Augmented Generation) implementation
"""

import os
import time
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np

# Import our custom modules
from config import RAGConfig, get_config, print_config
from document_processor import create_processor
from embeddings import create_embedding_manager
from vector_store import create_vector_store

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


class RAGSystem:
    """
    Complete RAG system implementation
    """
    
    def __init__(self, config: RAGConfig):
        self.config = config
        
        # Initialize components
        print("🚀 Initializing RAG System...")
        
        # Document processor
        self.document_processor = create_processor(
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap
        )
        print("✅ Document processor ready")
        
        # Embedding manager
        self.embedding_manager = create_embedding_manager(
            model_name=config.embedding.model_name,
            cache_dir="./embedding_cache"
        )
        print("✅ Embedding manager ready")
        
        # Vector store
        self.vector_store = create_vector_store(
            store_type="chroma",
            collection_name=config.vector_store.collection_name,
            persist_directory=config.vector_store.persist_directory,
            similarity_metric=config.vector_store.similarity_metric
        )
        print("✅ Vector store ready")
        
        # LLM client
        self._initialize_llm()
        print("✅ LLM client ready")
        
        print(f"🎉 RAG System initialized successfully!\n")
    
    def _initialize_llm(self):
        """Initialize LLM client based on configuration"""
        model_name = self.config.generation.model_name.lower()
        
        if "gpt" in model_name and OPENAI_AVAILABLE:
            if not self.config.openai_api_key:
                raise ValueError("OpenAI API key required for GPT models")
            self.llm_client = openai.OpenAI(api_key=self.config.openai_api_key)
            self.llm_type = "openai"
        
        elif "claude" in model_name and ANTHROPIC_AVAILABLE:
            if not self.config.anthropic_api_key:
                raise ValueError("Anthropic API key required for Claude models")
            self.llm_client = Anthropic(api_key=self.config.anthropic_api_key)
            self.llm_type = "anthropic"
        
        else:
            print("⚠️  Warning: Using mock LLM (no API key provided)")
            self.llm_client = None
            self.llm_type = "mock"
    
    def add_documents(self, documents: Union[str, List[str], Path, List[Path]], 
                     document_type: str = "auto") -> Dict[str, Any]:
        """
        Add documents to the RAG system
        
        Args:
            documents: File path(s) or directory path(s)
            document_type: Type of documents ("file", "directory", "url", "auto")
            
        Returns:
            Dictionary with ingestion statistics
        """
        print(f"📥 Adding documents to RAG system...")
        start_time = time.time()
        
        # Normalize input
        if isinstance(documents, (str, Path)):
            documents = [documents]
        
        all_chunks = []
        
        for doc_path in documents:
            doc_path = Path(doc_path) if isinstance(doc_path, str) else doc_path
            
            try:
                if document_type == "auto":
                    if doc_path.is_dir():
                        document_type = "directory"
                    elif doc_path.is_file():
                        document_type = "file"
                    else:
                        document_type = "url"
                
                if document_type == "file":
                    chunks = self.document_processor.process_file(doc_path)
                elif document_type == "directory":
                    chunks = self.document_processor.process_directory(doc_path, recursive=True)
                elif document_type == "url":
                    chunks = self.document_processor.process_url(str(doc_path))
                else:
                    raise ValueError(f"Unsupported document type: {document_type}")
                
                all_chunks.extend(chunks)
                print(f"  ✅ Processed {doc_path}: {len(chunks)} chunks")
                
            except Exception as e:
                print(f"  ❌ Failed to process {doc_path}: {e}")
        
        if not all_chunks:
            return {"status": "error", "message": "No documents were processed"}
        
        # Generate embeddings
        print(f"🔢 Generating embeddings for {len(all_chunks)} chunks...")
        enriched_chunks = self.embedding_manager.generate_chunk_embeddings(all_chunks)
        
        # Add to vector store
        print(f"🗄️  Adding chunks to vector store...")
        document_ids = self.vector_store.add_documents(enriched_chunks)
        
        end_time = time.time()
        
        stats = {
            "status": "success",
            "chunks_processed": len(all_chunks),
            "documents_added": len(document_ids),
            "processing_time": round(end_time - start_time, 2),
            "vector_store_stats": self.vector_store.get_collection_stats()
        }
        
        print(f"✅ Document ingestion completed in {stats['processing_time']}s")
        return stats
    
    def query(self, question: str, top_k: Optional[int] = None, 
             filters: Optional[Dict[str, Any]] = None,
             return_sources: bool = True) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            question: User question
            top_k: Number of documents to retrieve (uses config default if None)
            filters: Optional metadata filters
            return_sources: Whether to return source documents
            
        Returns:
            Dictionary with answer and metadata
        """
        print(f"❓ Processing query: {question[:100]}...")
        start_time = time.time()
        
        # Use config default if not specified
        if top_k is None:
            top_k = self.config.retrieval.top_k
        
        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([question])[0]
        
        # Retrieve relevant documents
        print(f"🔍 Retrieving top-{top_k} relevant documents...")
        retrieved_docs = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )
        
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "confidence": 0.0,
                "retrieval_time": time.time() - start_time
            }
        
        # Filter by similarity threshold
        filtered_docs = [
            doc for doc in retrieved_docs 
            if doc["similarity"] >= self.config.retrieval.similarity_threshold
        ]
        
        if not filtered_docs:
            return {
                "answer": "I couldn't find sufficiently relevant information to answer your question.",
                "sources": retrieved_docs if return_sources else [],
                "confidence": 0.0,
                "retrieval_time": time.time() - start_time
            }
        
        print(f"📄 Found {len(filtered_docs)} relevant documents")
        
        # Prepare context
        context = self._prepare_context(filtered_docs)
        
        # Generate answer
        print(f"🤖 Generating answer...")
        answer = self._generate_answer(question, context)
        
        end_time = time.time()
        
        # Calculate confidence based on similarity scores
        avg_similarity = np.mean([doc["similarity"] for doc in filtered_docs])
        confidence = min(avg_similarity * 1.2, 1.0)  # Scale and cap at 1.0
        
        result = {
            "answer": answer,
            "confidence": round(confidence, 3),
            "sources": filtered_docs if return_sources else [],
            "retrieval_time": round(end_time - start_time, 2),
            "context_length": len(context),
            "documents_used": len(filtered_docs)
        }
        
        print(f"✅ Query completed in {result['retrieval_time']}s (confidence: {result['confidence']})")
        return result
    
    def _prepare_context(self, documents: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved documents"""
        context_parts = []
        current_length = 0
        max_length = self.config.retrieval.max_context_length
        
        for i, doc in enumerate(documents):
            text = doc["text"]
            
            # Add source attribution
            source = doc["metadata"].get("source", f"Document {i+1}")
            attributed_text = f"[Source: {source}]\n{text}\n"
            
            # Check length limit
            if current_length + len(attributed_text) > max_length:
                if current_length == 0:  # First document is too long
                    # Truncate the first document
                    remaining_length = max_length - len(f"[Source: {source}]\n\n")
                    truncated_text = text[:remaining_length] + "..."
                    attributed_text = f"[Source: {source}]\n{truncated_text}\n"
                    context_parts.append(attributed_text)
                break
            
            context_parts.append(attributed_text)
            current_length += len(attributed_text)
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, question: str, context: str) -> str:
        """Generate answer using LLM"""
        
        # Prepare prompt
        prompt = f"""Context:
{context}

Question: {question}

Instructions: {self.config.generation.system_prompt}

Answer:"""
        
        try:
            if self.llm_type == "openai":
                response = self.llm_client.chat.completions.create(
                    model=self.config.generation.model_name,
                    messages=[
                        {"role": "system", "content": self.config.generation.system_prompt},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                    ],
                    temperature=self.config.generation.temperature,
                    max_tokens=self.config.generation.max_tokens
                )
                return response.choices[0].message.content.strip()
            
            elif self.llm_type == "anthropic":
                response = self.llm_client.messages.create(
                    model=self.config.generation.model_name,
                    max_tokens=self.config.generation.max_tokens,
                    temperature=self.config.generation.temperature,
                    system=self.config.generation.system_prompt,
                    messages=[
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                    ]
                )
                return response.content[0].text.strip()
            
            else:
                # Mock response for demo purposes
                return f"Mock answer: Based on the provided context, I can see information about {question.lower()}. However, this is a mock response since no LLM API key is configured."
        
        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            return "I apologize, but I encountered an error while generating the answer. Please try again."
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        return {
            "config": self.config.to_dict(),
            "vector_store": self.vector_store.get_collection_stats(),
            "embeddings": self.embedding_manager.get_cache_stats(),
            "llm_type": self.llm_type
        }
    
    def reset_system(self):
        """Reset the RAG system (clear all data)"""
        print("🔄 Resetting RAG system...")
        
        # Reset vector store
        if hasattr(self.vector_store, 'reset_collection'):
            self.vector_store.reset_collection()
        
        # Clear embedding cache
        self.embedding_manager.clear_cache()
        
        print("✅ RAG system reset complete")


def create_rag_system(config_name: str = "default") -> RAGSystem:
    """Create a RAG system with predefined configuration"""
    config = get_config(config_name)
    return RAGSystem(config)


def demo_rag_system():
    """Demonstrate the RAG system with sample data"""
    print("🎭 RAG System Demo\n")
    
    # Create RAG system
    rag = create_rag_system("default")
    print_config(rag.config)
    
    # Add sample documents
    sample_texts = [
        {
            "text": """Machine Learning is a subset of artificial intelligence (AI) that enables computers 
            to learn and make decisions without being explicitly programmed. It uses algorithms to 
            analyze data, identify patterns, and make predictions or recommendations.""",
            "metadata": {"topic": "ML", "source": "demo_doc_1"}
        },
        {
            "text": """Deep Learning is a specialized branch of machine learning that uses artificial neural 
            networks with multiple layers to model and understand complex patterns in data. It's 
            particularly effective for tasks like image recognition, natural language processing, 
            and speech recognition.""",
            "metadata": {"topic": "DL", "source": "demo_doc_2"}
        },
        {
            "text": """Natural Language Processing (NLP) is a field of AI that focuses on the interaction 
            between computers and human language. It involves teaching machines to understand, 
            interpret, and generate human language in a valuable way.""",
            "metadata": {"topic": "NLP", "source": "demo_doc_3"}
        }
    ]
    
    # Process and add documents
    print("\n📚 Adding sample documents...")
    chunks = []
    for doc in sample_texts:
        doc_chunks = rag.document_processor.process_text(doc["text"], doc["metadata"])
        chunks.extend(doc_chunks)
    
    # Generate embeddings and add to vector store
    enriched_chunks = rag.embedding_manager.generate_chunk_embeddings(chunks)
    rag.vector_store.add_documents(enriched_chunks)
    
    # Sample queries
    queries = [
        "What is machine learning?",
        "How does deep learning work?",
        "What is the difference between ML and DL?",
        "Tell me about natural language processing"
    ]
    
    print("\n🤔 Testing queries...")
    for query in queries:
        print(f"\n" + "="*60)
        print(f"Query: {query}")
        print("="*60)
        
        result = rag.query(query, top_k=2)
        
        print(f"Answer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Sources used: {result['documents_used']}")
        
        if result['sources']:
            print("\nTop sources:")
            for i, source in enumerate(result['sources'][:2], 1):
                print(f"  {i}. {source['text'][:100]}... (similarity: {source['similarity']:.3f})")
    
    # System stats
    print(f"\n📊 System Statistics:")
    stats = rag.get_system_stats()
    print(f"  Documents in vector store: {stats['vector_store']['document_count']}")
    print(f"  Cached embeddings: {stats['embeddings']['cached_embeddings']}")
    print(f"  LLM type: {stats['llm_type']}")
    
    print(f"\n✅ RAG system demo complete!")
    return rag


if __name__ == "__main__":
    # Run the demo
    try:
        demo_rag_system()
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("\n💡 Tips:")
        print("  - Make sure to install required packages: pip install -r ../requirements.txt")
        print("  - Set OPENAI_API_KEY environment variable for full functionality")
        print("  - Check that all dependencies are properly installed")
