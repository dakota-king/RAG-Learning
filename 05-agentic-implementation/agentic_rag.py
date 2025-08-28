"""
Main Agentic RAG System Implementation
"""

import os
import sys
from typing import Dict, List, Any, Optional, Union
from pathlib import Path

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent / "02-implementation"))

from agent_core import ReActAgent, PlanExecuteAgent, SelfRAGAgent, BaseAgent
from tools.base import BaseTool
from tools.search_tools import VectorSearchTool, WebSearchTool, DocumentSearchTool
from tools.calculation_tools import CalculatorTool, StatisticalTool, UnitConverterTool
from tools.web_tools import WebScrapeTool, APICallTool, WeatherTool
from tools.analysis_tools import DataAnalysisTool, TextAnalysisTool

# Import basic RAG components
try:
    from basic_rag import create_rag_system as create_basic_rag
    from vector_store import create_vector_store
    from embeddings import create_embedding_manager
    from document_processor import create_processor
    RAG_COMPONENTS_AVAILABLE = True
except ImportError:
    RAG_COMPONENTS_AVAILABLE = False
    print("⚠️  Basic RAG components not available. Some features may be limited.")


class AgenticRAGSystem:
    """
    Complete Agentic RAG System with multiple agents and tools
    """
    
    def __init__(self, 
                 agent_type: str = "react",
                 max_iterations: int = 10,
                 enable_web_search: bool = False,
                 llm_client=None):
        """
        Initialize the Agentic RAG System
        
        Args:
            agent_type: Type of agent ("react", "plan_execute", "self_rag")
            max_iterations: Maximum iterations for agent reasoning
            enable_web_search: Whether to enable web search capabilities
            llm_client: Optional LLM client for advanced reasoning
        """
        self.agent_type = agent_type
        self.max_iterations = max_iterations
        self.enable_web_search = enable_web_search
        self.llm_client = llm_client
        
        # Initialize RAG components
        self.vector_store = None
        self.embedding_manager = None
        self.document_processor = None
        
        if RAG_COMPONENTS_AVAILABLE:
            try:
                self._initialize_rag_components()
            except Exception as e:
                print(f"⚠️  Could not initialize RAG components: {e}")
        
        # Initialize tools
        self.tools = self._initialize_tools()
        
        # Initialize agent
        self.agent = self._initialize_agent()
        
        print(f"🤖 Agentic RAG System initialized with {agent_type} agent and {len(self.tools)} tools")
    
    def _initialize_rag_components(self):
        """Initialize basic RAG components"""
        try:
            # Vector store
            self.vector_store = create_vector_store(
                store_type="chroma",
                collection_name="agentic_rag_kb",
                persist_directory="./agentic_chroma_db"
            )
            
            # Embedding manager
            self.embedding_manager = create_embedding_manager(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                cache_dir="./agentic_embedding_cache"
            )
            
            # Document processor
            self.document_processor = create_processor(
                chunk_size=500,
                chunk_overlap=50
            )
            
            print("✅ RAG components initialized successfully")
            
        except Exception as e:
            print(f"❌ Failed to initialize RAG components: {e}")
            self.vector_store = None
            self.embedding_manager = None
            self.document_processor = None
    
    def _initialize_tools(self) -> List[BaseTool]:
        """Initialize available tools"""
        tools = []
        
        try:
            # Core search tools
            if self.vector_store and self.embedding_manager:
                tools.append(VectorSearchTool(self.vector_store, self.embedding_manager))
            
            if self.enable_web_search:
                tools.append(WebSearchTool())
            
            tools.append(DocumentSearchTool())
            
            # Calculation tools
            tools.append(CalculatorTool())
            tools.append(StatisticalTool())
            tools.append(UnitConverterTool())
            
            # Web tools
            tools.append(WebScrapeTool())
            tools.append(APICallTool())
            tools.append(WeatherTool())
            
            # Analysis tools
            tools.append(DataAnalysisTool())
            tools.append(TextAnalysisTool())
            
            print(f"✅ Initialized {len(tools)} tools")
            
        except Exception as e:
            print(f"❌ Error initializing tools: {e}")
        
        return tools
    
    def _initialize_agent(self) -> BaseAgent:
        """Initialize the specified agent type"""
        try:
            if self.agent_type.lower() == "react":
                agent = ReActAgent(
                    tools=self.tools,
                    max_iterations=self.max_iterations,
                    llm_client=self.llm_client
                )
            elif self.agent_type.lower() == "plan_execute":
                agent = PlanExecuteAgent(
                    tools=self.tools,
                    max_iterations=self.max_iterations,
                    llm_client=self.llm_client
                )
            elif self.agent_type.lower() == "self_rag":
                agent = SelfRAGAgent(
                    tools=self.tools,
                    max_iterations=min(self.max_iterations, 5),  # Self-RAG typically needs fewer iterations
                    llm_client=self.llm_client
                )
            else:
                print(f"⚠️  Unknown agent type '{self.agent_type}', defaulting to ReAct")
                agent = ReActAgent(
                    tools=self.tools,
                    max_iterations=self.max_iterations,
                    llm_client=self.llm_client
                )
            
            print(f"✅ Initialized {self.agent_type} agent")
            return agent
            
        except Exception as e:
            print(f"❌ Error initializing agent: {e}")
            # Fallback to basic ReAct agent
            return ReActAgent(tools=self.tools, max_iterations=self.max_iterations)
    
    def add_documents(self, documents: Union[str, List[str], Path, List[Path]], 
                     document_type: str = "auto") -> Dict[str, Any]:
        """
        Add documents to the knowledge base
        
        Args:
            documents: File path(s) or directory path(s)
            document_type: Type of documents ("file", "directory", "url", "auto")
            
        Returns:
            Dictionary with ingestion statistics
        """
        if not self.document_processor or not self.embedding_manager or not self.vector_store:
            return {
                "status": "error",
                "message": "RAG components not available. Cannot add documents."
            }
        
        try:
            print(f"📥 Adding documents to knowledge base...")
            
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
            
            stats = {
                "status": "success",
                "chunks_processed": len(all_chunks),
                "documents_added": len(document_ids),
                "vector_store_stats": self.vector_store.get_collection_stats()
            }
            
            print(f"✅ Document ingestion completed successfully")
            return stats
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Document ingestion failed: {str(e)}"
            }
    
    def query(self, 
              question: str, 
              context: str = "",
              agent_type: Optional[str] = None,
              max_iterations: Optional[int] = None,
              tools: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Query the agentic RAG system
        
        Args:
            question: User question
            context: Optional initial context
            agent_type: Override agent type for this query
            max_iterations: Override max iterations for this query
            tools: Specific tools to use (tool names)
            
        Returns:
            Dictionary with answer and execution details
        """
        print(f"❓ Processing agentic query: {question[:100]}...")
        
        # Use different agent if specified
        agent_to_use = self.agent
        if agent_type and agent_type.lower() != self.agent_type.lower():
            print(f"🔄 Switching to {agent_type} agent for this query")
            
            # Create temporary agent
            if agent_type.lower() == "react":
                agent_to_use = ReActAgent(self.tools, max_iterations or self.max_iterations, self.llm_client)
            elif agent_type.lower() == "plan_execute":
                agent_to_use = PlanExecuteAgent(self.tools, max_iterations or self.max_iterations, self.llm_client)
            elif agent_type.lower() == "self_rag":
                agent_to_use = SelfRAGAgent(self.tools, max_iterations or min(self.max_iterations, 5), self.llm_client)
        
        # Override max iterations if specified
        if max_iterations:
            agent_to_use.max_iterations = max_iterations
        
        # Filter tools if specified
        if tools:
            available_tool_names = {tool.get_name() for tool in self.tools}
            requested_tools = set(tools)
            invalid_tools = requested_tools - available_tool_names
            
            if invalid_tools:
                print(f"⚠️  Invalid tools requested: {invalid_tools}")
                print(f"Available tools: {available_tool_names}")
            
            # Create filtered tool list
            filtered_tools = [tool for tool in self.tools if tool.get_name() in requested_tools]
            agent_to_use.tools = {tool.get_name(): tool for tool in filtered_tools}
            print(f"🔧 Using {len(filtered_tools)} specific tools: {[tool.get_name() for tool in filtered_tools]}")
        
        try:
            # Process query with agent
            result = agent_to_use.process_query(question, context)
            
            # Add system metadata
            result["system_info"] = {
                "agent_type": agent_type or self.agent_type,
                "tools_available": len(self.tools),
                "rag_components_available": RAG_COMPONENTS_AVAILABLE,
                "web_search_enabled": self.enable_web_search
            }
            
            print(f"✅ Query processed successfully")
            return result
            
        except Exception as e:
            print(f"❌ Query processing failed: {e}")
            return {
                "answer": f"I apologize, but I encountered an error while processing your query: {str(e)}",
                "success": False,
                "error": str(e),
                "trace": [],
                "system_info": {
                    "agent_type": agent_type or self.agent_type,
                    "tools_available": len(self.tools),
                    "error_occurred": True
                }
            }
    
    def get_available_tools(self) -> List[Dict[str, Any]]:
        """Get information about available tools"""
        return [
            {
                "name": tool.get_name(),
                "description": tool.get_description(),
                "parameters": tool.get_parameters(),
                "statistics": tool.get_statistics()
            }
            for tool in self.tools
        ]
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        stats = {
            "agent_type": self.agent_type,
            "max_iterations": self.max_iterations,
            "tools_count": len(self.tools),
            "web_search_enabled": self.enable_web_search,
            "rag_components_available": RAG_COMPONENTS_AVAILABLE,
            "tool_statistics": {}
        }
        
        # Add tool statistics
        for tool in self.tools:
            tool_stats = tool.get_statistics()
            stats["tool_statistics"][tool.get_name()] = tool_stats
        
        # Add RAG component stats if available
        if self.vector_store:
            stats["vector_store"] = self.vector_store.get_collection_stats()
        
        if self.embedding_manager:
            stats["embeddings"] = self.embedding_manager.get_cache_stats()
        
        return stats
    
    def reset_system(self):
        """Reset the system state"""
        print("🔄 Resetting agentic RAG system...")
        
        # Reset agent trace
        if self.agent:
            self.agent.reset_trace()
        
        # Reset vector store if available
        if self.vector_store and hasattr(self.vector_store, 'reset_collection'):
            self.vector_store.reset_collection()
        
        # Clear embedding cache if available
        if self.embedding_manager:
            self.embedding_manager.clear_cache()
        
        print("✅ System reset complete")


def create_agentic_rag(agent_type: str = "react", 
                      enable_web_search: bool = False,
                      max_iterations: int = 10) -> AgenticRAGSystem:
    """
    Factory function to create an agentic RAG system
    
    Args:
        agent_type: Type of agent ("react", "plan_execute", "self_rag")
        enable_web_search: Whether to enable web search capabilities
        max_iterations: Maximum iterations for agent reasoning
        
    Returns:
        Configured AgenticRAGSystem instance
    """
    return AgenticRAGSystem(
        agent_type=agent_type,
        max_iterations=max_iterations,
        enable_web_search=enable_web_search
    )


def demo_agentic_rag():
    """Demonstrate the agentic RAG system"""
    print("🎭 Agentic RAG System Demo")
    print("=" * 50)
    
    # Create agentic RAG system
    rag = create_agentic_rag(agent_type="react", enable_web_search=False)
    
    # Show available tools
    print(f"\n🛠️  Available Tools:")
    tools = rag.get_available_tools()
    for tool in tools:
        print(f"  • {tool['name']}: {tool['description']}")
    
    # Demo queries for different capabilities
    demo_queries = [
        {
            "query": "What is 25 * 17 + 143?",
            "description": "Mathematical calculation"
        },
        {
            "query": "Convert 100 fahrenheit to celsius",
            "description": "Unit conversion"
        },
        {
            "query": "Analyze this text for sentiment: 'I love this product! It's amazing and works perfectly. Best purchase ever!'",
            "description": "Text analysis"
        },
        {
            "query": "Calculate the mean and standard deviation of these numbers: [12, 15, 18, 22, 25, 28, 31, 35]",
            "description": "Statistical analysis"
        }
    ]
    
    print(f"\n🤔 Testing Agent Capabilities:")
    for i, demo in enumerate(demo_queries, 1):
        print(f"\n{'-'*60}")
        print(f"Demo {i}: {demo['description']}")
        print(f"Query: {demo['query']}")
        print(f"{'-'*60}")
        
        try:
            result = rag.query(demo["query"])
            print(f"Answer: {result['answer']}")
            print(f"Success: {result.get('success', 'Unknown')}")
            print(f"Steps taken: {result.get('iterations', 0)}")
            
            if result.get('trace'):
                print(f"Agent reasoning steps:")
                for step in result['trace'][:3]:  # Show first 3 steps
                    print(f"  • Step {step['step_number']}: {step['reasoning'][:100]}...")
            
        except Exception as e:
            print(f"❌ Demo failed: {e}")
    
    # System statistics
    print(f"\n📊 System Statistics:")
    stats = rag.get_system_stats()
    print(f"  Agent Type: {stats['agent_type']}")
    print(f"  Tools Available: {stats['tools_count']}")
    print(f"  Web Search: {stats['web_search_enabled']}")
    print(f"  RAG Components: {stats['rag_components_available']}")
    
    print(f"\n✅ Agentic RAG demo complete!")
    return rag


if __name__ == "__main__":
    # Run the demo
    try:
        demo_agentic_rag()
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("\n💡 Tips:")
        print("  - Make sure to install required packages: pip install -r ../requirements.txt")
        print("  - Ensure all dependencies are properly installed")
        print("  - Check that the basic RAG implementation is available")
