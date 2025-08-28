"""
Search-related tools for agentic RAG system
"""

import os
import sys
from typing import Dict, Any, List, Optional
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from tools.base import BaseTool, ToolResult

try:
    import requests
    from bs4 import BeautifulSoup
    WEB_AVAILABLE = True
except ImportError:
    WEB_AVAILABLE = False

# Import RAG components from parent implementation
try:
    sys.path.append(str(Path(__file__).parent.parent.parent / "02-implementation"))
    from vector_store import create_vector_store
    from embeddings import create_embedding_manager
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


class VectorSearchTool(BaseTool):
    """
    Tool for searching vector databases (knowledge bases)
    """
    
    def __init__(self, vector_store=None, embedding_manager=None):
        super().__init__()
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        
        # Initialize default components if not provided
        if not self.vector_store and RAG_AVAILABLE:
            try:
                self.vector_store = create_vector_store(
                    store_type="chroma",
                    collection_name="agentic_rag_kb"
                )
            except Exception:
                self.vector_store = None
        
        if not self.embedding_manager and RAG_AVAILABLE:
            try:
                self.embedding_manager = create_embedding_manager()
            except Exception:
                self.embedding_manager = None
    
    def get_name(self) -> str:
        return "vector_search"
    
    def get_description(self) -> str:
        return "Search the knowledge base using vector similarity to find relevant documents and information"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "The search query to find relevant documents",
                "required": True
            },
            "top_k": {
                "type": "integer",
                "description": "Number of top results to return",
                "required": False,
                "default": 5,
                "minimum": 1,
                "maximum": 20
            },
            "similarity_threshold": {
                "type": "float",
                "description": "Minimum similarity threshold for results",
                "required": False,
                "default": 0.0,
                "minimum": 0.0,
                "maximum": 1.0
            },
            "filters": {
                "type": "object",
                "description": "Metadata filters to apply to search",
                "required": False
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        query = kwargs["query"]
        top_k = kwargs.get("top_k", 5)
        similarity_threshold = kwargs.get("similarity_threshold", 0.0)
        filters = kwargs.get("filters", {})
        
        if not self.vector_store or not self.embedding_manager:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "query": query},
                error="Vector store or embedding manager not available"
            )
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_manager.generate_embeddings([query])[0]
            
            # Search vector store
            results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                filters=filters if filters else None
            )
            
            # Filter by similarity threshold
            filtered_results = [
                result for result in results 
                if result.get("similarity", 0.0) >= similarity_threshold
            ]
            
            # Format results for agent consumption
            formatted_results = []
            for i, result in enumerate(filtered_results):
                formatted_results.append({
                    "rank": i + 1,
                    "text": result.get("text", ""),
                    "similarity": result.get("similarity", 0.0),
                    "source": result.get("metadata", {}).get("source", "Unknown"),
                    "metadata": result.get("metadata", {})
                })
            
            return ToolResult(
                success=True,
                data=formatted_results,
                metadata={
                    "tool": self.name,
                    "query": query,
                    "total_results": len(results),
                    "filtered_results": len(filtered_results),
                    "top_k": top_k,
                    "similarity_threshold": similarity_threshold
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "query": query},
                error=f"Vector search failed: {str(e)}"
            )


class WebSearchTool(BaseTool):
    """
    Tool for searching the web for current information
    """
    
    def __init__(self, api_key: Optional[str] = None, search_engine: str = "duckduckgo"):
        super().__init__()
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.search_engine = search_engine
        self.custom_search_engine_id = os.getenv("GOOGLE_CSE_ID")
    
    def get_name(self) -> str:
        return "web_search"
    
    def get_description(self) -> str:
        return "Search the web for current information, news, and real-time data"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "The search query to find web information",
                "required": True
            },
            "num_results": {
                "type": "integer", 
                "description": "Number of search results to return",
                "required": False,
                "default": 5,
                "minimum": 1,
                "maximum": 10
            },
            "include_snippets": {
                "type": "boolean",
                "description": "Whether to include content snippets from results",
                "required": False,
                "default": True
            },
            "safe_search": {
                "type": "string",
                "description": "Safe search setting",
                "required": False,
                "default": "moderate",
                "enum": ["off", "moderate", "strict"]
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        query = kwargs["query"]
        num_results = kwargs.get("num_results", 5)
        include_snippets = kwargs.get("include_snippets", True)
        safe_search = kwargs.get("safe_search", "moderate")
        
        if not WEB_AVAILABLE:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "query": query},
                error="Web search dependencies not available (requests, beautifulsoup4)"
            )
        
        try:
            if self.search_engine == "google" and self.api_key and self.custom_search_engine_id:
                results = self._google_search(query, num_results, safe_search)
            else:
                # Fallback to DuckDuckGo-style search (simplified)
                results = self._duckduckgo_search(query, num_results, include_snippets)
            
            return ToolResult(
                success=True,
                data=results,
                metadata={
                    "tool": self.name,
                    "query": query,
                    "num_results": len(results),
                    "search_engine": self.search_engine
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "query": query},
                error=f"Web search failed: {str(e)}"
            )
    
    def _google_search(self, query: str, num_results: int, safe_search: str) -> List[Dict[str, Any]]:
        """Search using Google Custom Search API"""
        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.api_key,
            "cx": self.custom_search_engine_id,
            "q": query,
            "num": num_results,
            "safe": safe_search
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        results = []
        
        for item in data.get("items", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
                "source": "Google Search"
            })
        
        return results
    
    def _duckduckgo_search(self, query: str, num_results: int, include_snippets: bool) -> List[Dict[str, Any]]:
        """
        Simplified web search using DuckDuckGo (for demonstration)
        Note: This is a basic implementation. In production, use proper APIs.
        """
        # This is a mock implementation for demonstration
        # In a real implementation, you would use DuckDuckGo's API or web scraping
        
        mock_results = [
            {
                "title": f"Search result {i+1} for: {query}",
                "url": f"https://example.com/result-{i+1}",
                "snippet": f"This is a mock snippet for search result {i+1} related to {query}. " +
                          "In a real implementation, this would contain actual web content.",
                "source": "Mock Web Search"
            }
            for i in range(min(num_results, 3))  # Return up to 3 mock results
        ]
        
        if not include_snippets:
            for result in mock_results:
                result.pop("snippet", None)
        
        return mock_results


class DocumentSearchTool(BaseTool):
    """
    Tool for searching specific documents or document collections
    """
    
    def __init__(self, document_store: Optional[Dict[str, str]] = None):
        super().__init__()
        self.document_store = document_store or {}
    
    def get_name(self) -> str:
        return "document_search"
    
    def get_description(self) -> str:
        return "Search within specific documents or document collections for targeted information"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "The search query to find within documents",
                "required": True
            },
            "document_ids": {
                "type": "array",
                "description": "Specific document IDs to search within",
                "required": False
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Whether the search should be case sensitive",
                "required": False,
                "default": False
            },
            "max_matches": {
                "type": "integer",
                "description": "Maximum number of matches to return per document",
                "required": False,
                "default": 5,
                "minimum": 1,
                "maximum": 20
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        query = kwargs["query"]
        document_ids = kwargs.get("document_ids", [])
        case_sensitive = kwargs.get("case_sensitive", False)
        max_matches = kwargs.get("max_matches", 5)
        
        try:
            results = []
            search_query = query if case_sensitive else query.lower()
            
            # Determine which documents to search
            docs_to_search = (
                {doc_id: content for doc_id, content in self.document_store.items() 
                 if doc_id in document_ids}
                if document_ids
                else self.document_store
            )
            
            for doc_id, content in docs_to_search.items():
                search_content = content if case_sensitive else content.lower()
                
                # Find all occurrences
                matches = []
                start = 0
                match_count = 0
                
                while match_count < max_matches:
                    pos = search_content.find(search_query, start)
                    if pos == -1:
                        break
                    
                    # Extract context around the match
                    context_start = max(0, pos - 100)
                    context_end = min(len(content), pos + len(query) + 100)
                    context = content[context_start:context_end]
                    
                    matches.append({
                        "position": pos,
                        "context": context,
                        "match": content[pos:pos + len(query)]
                    })
                    
                    start = pos + 1
                    match_count += 1
                
                if matches:
                    results.append({
                        "document_id": doc_id,
                        "matches": matches,
                        "total_matches": len(matches)
                    })
            
            return ToolResult(
                success=True,
                data=results,
                metadata={
                    "tool": self.name,
                    "query": query,
                    "documents_searched": len(docs_to_search),
                    "documents_with_matches": len(results),
                    "case_sensitive": case_sensitive
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "query": query},
                error=f"Document search failed: {str(e)}"
            )
    
    def add_document(self, doc_id: str, content: str):
        """Add a document to the searchable store"""
        self.document_store[doc_id] = content
    
    def remove_document(self, doc_id: str):
        """Remove a document from the searchable store"""
        self.document_store.pop(doc_id, None)
    
    def get_document_count(self) -> int:
        """Get the number of documents in the store"""
        return len(self.document_store)
