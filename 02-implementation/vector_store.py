"""
Vector store implementation for RAG system
"""

import os
import uuid
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
import json

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class BaseVectorStore:
    """
    Base class for vector stores
    """
    
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector store"""
        raise NotImplementedError
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, 
              filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        raise NotImplementedError
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents from the vector store"""
        raise NotImplementedError
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        raise NotImplementedError


class ChromaVectorStore(BaseVectorStore):
    """
    Chroma DB vector store implementation
    """
    
    def __init__(self, collection_name: str = "rag_documents", 
                 persist_directory: str = "./chroma_db",
                 similarity_metric: str = "cosine"):
        
        if not CHROMA_AVAILABLE:
            raise ImportError("chromadb package required")
        
        super().__init__(collection_name)
        
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(exist_ok=True)
        self.similarity_metric = similarity_metric
        
        # Initialize Chroma client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(allow_reset=True)
        )
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(
                name=collection_name,
                embedding_function=None  # We'll provide embeddings directly
            )
            print(f"📂 Loaded existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                embedding_function=None,
                metadata={"hnsw:space": similarity_metric}
            )
            print(f"🆕 Created new collection: {collection_name}")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents with embeddings to Chroma"""
        if not documents:
            return []
        
        # Prepare data for Chroma
        ids = []
        embeddings = []
        metadatas = []
        texts = []
        
        for doc in documents:
            # Generate ID if not provided
            doc_id = doc.get("id", str(uuid.uuid4()))
            ids.append(doc_id)
            
            # Extract embedding
            if "embedding" not in doc:
                raise ValueError("Document must contain 'embedding' field")
            
            embedding = doc["embedding"]
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()
            embeddings.append(embedding)
            
            # Extract metadata (exclude embedding and text)
            metadata = doc.get("metadata", {}).copy()
            metadata["doc_id"] = doc_id
            metadatas.append(metadata)
            
            # Extract text
            texts.append(doc.get("text", ""))
        
        # Add to collection
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts
            )
            print(f"✅ Added {len(documents)} documents to {self.collection_name}")
            return ids
            
        except Exception as e:
            print(f"❌ Error adding documents: {e}")
            raise
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, 
              filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents in Chroma"""
        
        # Convert numpy array to list
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        # Prepare where clause for filtering
        where_clause = None
        if filters:
            where_clause = {}
            for key, value in filters.items():
                where_clause[key] = value
        
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause,
                include=["documents", "metadatas", "distances", "embeddings"]
            )
            
            # Format results
            formatted_results = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    result = {
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i] if results["documents"] else "",
                        "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                        "distance": results["distances"][0][i] if results["distances"] else 0.0,
                        "similarity": 1 - results["distances"][0][i] if results["distances"] else 1.0
                    }
                    
                    if results["embeddings"] and results["embeddings"][0]:
                        result["embedding"] = np.array(results["embeddings"][0][i])
                    
                    formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error searching documents: {e}")
            return []
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents from Chroma"""
        try:
            self.collection.delete(ids=document_ids)
            print(f"🗑️  Deleted {len(document_ids)} documents")
            return True
        except Exception as e:
            print(f"❌ Error deleting documents: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get Chroma collection statistics"""
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": str(self.persist_directory),
                "similarity_metric": self.similarity_metric
            }
        except Exception as e:
            print(f"❌ Error getting stats: {e}")
            return {}
    
    def reset_collection(self):
        """Reset the collection (delete all documents)"""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": self.similarity_metric}
            )
            print(f"🔄 Reset collection: {self.collection_name}")
        except Exception as e:
            print(f"❌ Error resetting collection: {e}")


class FAISSVectorStore(BaseVectorStore):
    """
    FAISS vector store implementation (for local/fast similarity search)
    """
    
    def __init__(self, collection_name: str = "rag_documents",
                 dimension: int = 384,
                 index_type: str = "flat"):
        
        if not FAISS_AVAILABLE:
            raise ImportError("faiss-cpu or faiss-gpu package required")
        
        super().__init__(collection_name)
        
        self.dimension = dimension
        self.index_type = index_type
        
        # Create FAISS index
        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
        elif index_type == "ivf":
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Storage for documents and metadata
        self.documents = {}
        self.id_to_index = {}
        self.index_to_id = {}
        self.next_index = 0
        
        print(f"🔧 Created FAISS index: {index_type} (dimension: {dimension})")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents to FAISS index"""
        if not documents:
            return []
        
        # Prepare embeddings and metadata
        embeddings = []
        ids = []
        
        for doc in documents:
            # Generate ID if not provided
            doc_id = doc.get("id", str(uuid.uuid4()))
            ids.append(doc_id)
            
            # Extract embedding
            if "embedding" not in doc:
                raise ValueError("Document must contain 'embedding' field")
            
            embedding = doc["embedding"]
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            
            # Normalize for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding)
            
            # Store document
            self.documents[doc_id] = {
                "text": doc.get("text", ""),
                "metadata": doc.get("metadata", {}),
                "embedding": embedding
            }
            
            # Update mappings
            self.id_to_index[doc_id] = self.next_index
            self.index_to_id[self.next_index] = doc_id
            self.next_index += 1
        
        # Add to FAISS index
        embeddings_array = np.array(embeddings).astype('float32')
        
        if self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(embeddings_array)
        
        self.index.add(embeddings_array)
        
        print(f"✅ Added {len(documents)} documents to FAISS index")
        return ids
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5,
              filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents in FAISS"""
        
        if self.index.ntotal == 0:
            return []
        
        # Normalize query embedding
        if isinstance(query_embedding, list):
            query_embedding = np.array(query_embedding)
        
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        similarities, indices = self.index.search(query_embedding, top_k)
        
        # Format results
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx == -1:  # No more results
                break
            
            doc_id = self.index_to_id[idx]
            doc = self.documents[doc_id]
            
            # Apply filters if specified
            if filters:
                metadata = doc["metadata"]
                if not all(metadata.get(k) == v for k, v in filters.items()):
                    continue
            
            result = {
                "id": doc_id,
                "text": doc["text"],
                "metadata": doc["metadata"],
                "similarity": float(similarity),
                "distance": float(1 - similarity),
                "embedding": doc["embedding"]
            }
            
            results.append(result)
        
        return results
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents (FAISS doesn't support deletion, so we mark as deleted)"""
        deleted_count = 0
        for doc_id in document_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
                deleted_count += 1
        
        print(f"🗑️  Marked {deleted_count} documents as deleted")
        return deleted_count > 0
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get FAISS index statistics"""
        return {
            "collection_name": self.collection_name,
            "document_count": len(self.documents),
            "index_size": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type
        }
    
    def save_index(self, filepath: str):
        """Save FAISS index to disk"""
        faiss.write_index(self.index, filepath)
        
        # Save metadata
        metadata_file = filepath.replace(".index", "_metadata.json")
        metadata = {
            "documents": {k: {
                "text": v["text"],
                "metadata": v["metadata"],
                "embedding": v["embedding"].tolist()
            } for k, v in self.documents.items()},
            "id_to_index": self.id_to_index,
            "index_to_id": {str(k): v for k, v in self.index_to_id.items()},
            "next_index": self.next_index,
            "dimension": self.dimension,
            "index_type": self.index_type
        }
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f)
        
        print(f"💾 Saved FAISS index to {filepath}")
    
    def load_index(self, filepath: str):
        """Load FAISS index from disk"""
        self.index = faiss.read_index(filepath)
        
        # Load metadata
        metadata_file = filepath.replace(".index", "_metadata.json")
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Restore documents
        self.documents = {}
        for k, v in metadata["documents"].items():
            self.documents[k] = {
                "text": v["text"],
                "metadata": v["metadata"],
                "embedding": np.array(v["embedding"])
            }
        
        self.id_to_index = metadata["id_to_index"]
        self.index_to_id = {int(k): v for k, v in metadata["index_to_id"].items()}
        self.next_index = metadata["next_index"]
        
        print(f"📂 Loaded FAISS index from {filepath}")


def create_vector_store(store_type: str = "chroma", **kwargs) -> BaseVectorStore:
    """Factory function to create vector stores"""
    
    if store_type.lower() == "chroma":
        return ChromaVectorStore(**kwargs)
    elif store_type.lower() == "faiss":
        return FAISSVectorStore(**kwargs)
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")


if __name__ == "__main__":
    # Demo vector store operations
    print("🗄️  Vector Store Demo\n")
    
    # Create sample documents with embeddings
    sample_docs = [
        {
            "id": "doc1",
            "text": "Machine learning is a subset of artificial intelligence",
            "embedding": np.random.rand(384).astype('float32'),
            "metadata": {"topic": "AI", "source": "demo"}
        },
        {
            "id": "doc2", 
            "text": "Deep learning uses neural networks with multiple layers",
            "embedding": np.random.rand(384).astype('float32'),
            "metadata": {"topic": "AI", "source": "demo"}
        },
        {
            "id": "doc3",
            "text": "Python is a popular programming language",
            "embedding": np.random.rand(384).astype('float32'),
            "metadata": {"topic": "Programming", "source": "demo"}
        }
    ]
    
    # Test different vector stores
    stores_to_test = []
    
    if CHROMA_AVAILABLE:
        stores_to_test.append(("Chroma", "chroma"))
    
    if FAISS_AVAILABLE:
        stores_to_test.append(("FAISS", "faiss"))
    
    for store_name, store_type in stores_to_test:
        print(f"🧪 Testing {store_name} Vector Store:")
        
        try:
            # Create store
            store = create_vector_store(
                store_type=store_type,
                collection_name=f"demo_{store_type}",
                dimension=384
            )
            
            # Add documents
            ids = store.add_documents(sample_docs)
            print(f"  Added documents with IDs: {ids}")
            
            # Get stats
            stats = store.get_collection_stats()
            print(f"  Collection stats: {stats}")
            
            # Search
            query_embedding = np.random.rand(384).astype('float32')
            results = store.search(query_embedding, top_k=2)
            print(f"  Search returned {len(results)} results")
            
            for i, result in enumerate(results):
                print(f"    {i+1}. {result['text'][:50]}... (similarity: {result['similarity']:.4f})")
            
            # Test filtering (Chroma only)
            if store_type == "chroma":
                filtered_results = store.search(
                    query_embedding, 
                    top_k=5, 
                    filters={"topic": "AI"}
                )
                print(f"  Filtered search (topic=AI): {len(filtered_results)} results")
            
            print(f"  ✅ {store_name} test completed\n")
            
        except Exception as e:
            print(f"  ❌ {store_name} test failed: {e}\n")
    
    print("🎯 Vector store demo complete!")
    print("💡 Choose Chroma for production, FAISS for local/fast prototyping")
