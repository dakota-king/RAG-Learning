"""
Agentic RAG Design Patterns and Examples
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union, Tuple
from enum import Enum
import json
from dataclasses import dataclass
import time


class AgentState(Enum):
    """States for agentic RAG systems"""
    PLANNING = "planning"
    RETRIEVING = "retrieving" 
    ANALYZING = "analyzing"
    REASONING = "reasoning"
    ACTING = "acting"
    GENERATING = "generating"
    VALIDATING = "validating"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class AgentAction:
    """Represents an action an agent can take"""
    action_type: str
    parameters: Dict[str, Any]
    reasoning: str
    confidence: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "parameters": self.parameters,
            "reasoning": self.reasoning,
            "confidence": self.confidence
        }


@dataclass
class AgentObservation:
    """Represents the result of an agent action"""
    success: bool
    data: Any
    metadata: Dict[str, Any]
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "metadata": self.metadata,
            "error": self.error
        }


class AgentTool(ABC):
    """Abstract base class for agent tools"""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the name of this tool"""
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return a description of what this tool does"""
        pass
    
    @abstractmethod
    def get_parameters(self) -> Dict[str, Any]:
        """Return the parameters this tool accepts"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> AgentObservation:
        """Execute the tool with given parameters"""
        pass


class MockSearchTool(AgentTool):
    """Mock search tool for demonstration"""
    
    def get_name(self) -> str:
        return "search_knowledge_base"
    
    def get_description(self) -> str:
        return "Search the knowledge base for relevant information"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "query": {"type": "string", "description": "Search query"},
            "top_k": {"type": "integer", "description": "Number of results", "default": 5}
        }
    
    def execute(self, **kwargs) -> AgentObservation:
        query = kwargs.get("query", "")
        top_k = kwargs.get("top_k", 5)
        
        # Mock search results
        results = [
            f"Mock result {i+1} for query: {query}" 
            for i in range(min(top_k, 3))
        ]
        
        return AgentObservation(
            success=True,
            data=results,
            metadata={"query": query, "results_count": len(results)}
        )


class MockCalculatorTool(AgentTool):
    """Mock calculator tool for demonstration"""
    
    def get_name(self) -> str:
        return "calculator"
    
    def get_description(self) -> str:
        return "Perform mathematical calculations"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
        }
    
    def execute(self, **kwargs) -> AgentObservation:
        expression = kwargs.get("expression", "")
        
        try:
            # Simple evaluation (in practice, use a safer evaluator)
            result = eval(expression)
            return AgentObservation(
                success=True,
                data=result,
                metadata={"expression": expression}
            )
        except Exception as e:
            return AgentObservation(
                success=False,
                data=None,
                metadata={"expression": expression},
                error=str(e)
            )


class ReActAgent:
    """
    Implementation of the ReAct (Reasoning + Acting) pattern
    """
    
    def __init__(self, tools: List[AgentTool], max_iterations: int = 10):
        self.tools = {tool.get_name(): tool for tool in tools}
        self.max_iterations = max_iterations
        self.trace = []  # Store the reasoning trace
    
    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of available tools"""
        descriptions = []
        for tool in self.tools.values():
            params = json.dumps(tool.get_parameters(), indent=2)
            descriptions.append(
                f"Tool: {tool.get_name()}\n"
                f"Description: {tool.get_description()}\n"
                f"Parameters: {params}"
            )
        return "\n\n".join(descriptions)
    
    def decide_action(self, query: str, context: str) -> AgentAction:
        """
        Decide what action to take next
        In a real implementation, this would use an LLM
        """
        # Mock decision-making logic
        if "calculate" in query.lower() or any(op in query for op in ["+", "-", "*", "/"]):
            # Extract mathematical expression (simplified)
            import re
            math_pattern = r'[\d\+\-\*/\(\)\.\s]+'
            matches = re.findall(math_pattern, query)
            expression = matches[0].strip() if matches else "1+1"
            
            return AgentAction(
                action_type="calculator",
                parameters={"expression": expression},
                reasoning=f"Query contains mathematical elements, using calculator to evaluate: {expression}",
                confidence=0.8
            )
        
        elif "search" in context.lower() or len(context.split()) < 10:
            return AgentAction(
                action_type="search_knowledge_base",
                parameters={"query": query, "top_k": 3},
                reasoning="Need more information from knowledge base to answer the query",
                confidence=0.9
            )
        
        else:
            return AgentAction(
                action_type="generate_response",
                parameters={"query": query, "context": context},
                reasoning="Have sufficient context to generate a response",
                confidence=0.7
            )
    
    def execute_action(self, action: AgentAction) -> AgentObservation:
        """Execute an action using the appropriate tool"""
        if action.action_type == "generate_response":
            # Mock response generation
            return AgentObservation(
                success=True,
                data=f"Based on the available information: {action.parameters.get('context', '')}",
                metadata={"action": "generate_response"}
            )
        
        tool = self.tools.get(action.action_type)
        if not tool:
            return AgentObservation(
                success=False,
                data=None,
                metadata={},
                error=f"Unknown tool: {action.action_type}"
            )
        
        return tool.execute(**action.parameters)
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a query using the ReAct pattern
        """
        print(f"🤖 ReAct Agent processing: {query}")
        
        context = ""
        iteration = 0
        
        while iteration < self.max_iterations:
            iteration += 1
            
            # Reasoning step
            print(f"\n--- Iteration {iteration} ---")
            print(f"💭 Current context length: {len(context)} characters")
            
            # Decide action
            action = self.decide_action(query, context)
            print(f"🎯 Action: {action.action_type}")
            print(f"💡 Reasoning: {action.reasoning}")
            
            # Store in trace
            self.trace.append({
                "iteration": iteration,
                "thought": action.reasoning,
                "action": action.to_dict()
            })
            
            # Execute action
            observation = self.execute_action(action)
            print(f"👀 Observation: {observation.success}")
            
            # Store observation in trace
            self.trace[-1]["observation"] = observation.to_dict()
            
            if not observation.success:
                print(f"❌ Action failed: {observation.error}")
                break
            
            # Check if we're done
            if action.action_type == "generate_response":
                print(f"✅ Generated response: {observation.data}")
                return {
                    "response": observation.data,
                    "trace": self.trace,
                    "iterations": iteration
                }
            
            # Update context with observation
            if isinstance(observation.data, list):
                context += "\n".join(str(item) for item in observation.data) + "\n"
            else:
                context += str(observation.data) + "\n"
        
        return {
            "response": "Maximum iterations reached without generating response",
            "trace": self.trace,
            "iterations": iteration
        }


class PlanAndExecuteAgent:
    """
    Implementation of the Plan-and-Execute pattern
    """
    
    def __init__(self, tools: List[AgentTool]):
        self.tools = {tool.get_name(): tool for tool in tools}
        self.plan = []
        self.execution_results = []
    
    def create_plan(self, query: str) -> List[Dict[str, Any]]:
        """
        Create a plan to answer the query
        In a real implementation, this would use an LLM
        """
        plan = []
        
        # Simple planning logic
        if "calculate" in query.lower():
            plan.append({
                "step": 1,
                "action": "calculator",
                "description": "Perform calculation",
                "parameters": {"expression": "1+1"}  # Would extract from query
            })
        
        if any(word in query.lower() for word in ["what", "how", "why", "explain"]):
            plan.append({
                "step": len(plan) + 1,
                "action": "search_knowledge_base",
                "description": "Search for relevant information",
                "parameters": {"query": query}
            })
        
        plan.append({
            "step": len(plan) + 1,
            "action": "synthesize",
            "description": "Synthesize information into final response",
            "parameters": {"query": query}
        })
        
        return plan
    
    def execute_plan(self, plan: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Execute the created plan"""
        results = []
        context = ""
        
        for step in plan:
            print(f"\n📋 Executing Step {step['step']}: {step['description']}")
            
            if step["action"] == "synthesize":
                # Final synthesis step
                response = f"Based on the gathered information: {context}"
                results.append({
                    "step": step["step"],
                    "result": response,
                    "success": True
                })
                break
            
            # Execute tool
            tool = self.tools.get(step["action"])
            if tool:
                observation = tool.execute(**step["parameters"])
                results.append({
                    "step": step["step"],
                    "result": observation.data,
                    "success": observation.success,
                    "error": observation.error
                })
                
                if observation.success:
                    context += str(observation.data) + "\n"
            else:
                results.append({
                    "step": step["step"],
                    "result": None,
                    "success": False,
                    "error": f"Unknown tool: {step['action']}"
                })
        
        return {
            "plan": plan,
            "execution_results": results,
            "final_context": context
        }
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process query using plan-and-execute pattern"""
        print(f"📋 Plan-and-Execute Agent processing: {query}")
        
        # Planning phase
        print("\n🎯 Planning Phase:")
        plan = self.create_plan(query)
        for step in plan:
            print(f"  Step {step['step']}: {step['description']}")
        
        # Execution phase
        print("\n⚡ Execution Phase:")
        results = self.execute_plan(plan)
        
        # Extract final response
        final_result = results["execution_results"][-1]
        response = final_result["result"] if final_result["success"] else "Failed to generate response"
        
        return {
            "response": response,
            "plan": plan,
            "execution_results": results["execution_results"]
        }


class SelfRAGAgent:
    """
    Implementation of Self-RAG (Self-Reflective RAG) pattern
    """
    
    def __init__(self, tools: List[AgentTool]):
        self.tools = {tool.get_name(): tool for tool in tools}
        self.reflection_history = []
    
    def should_retrieve(self, query: str, context: str) -> Tuple[bool, str]:
        """
        Decide whether retrieval is needed
        Returns (should_retrieve, reasoning)
        """
        if len(context) < 50:
            return True, "Context is too short, need more information"
        
        # Check if query contains specific terms that need fresh information
        current_terms = ["today", "now", "recent", "latest", "current"]
        if any(term in query.lower() for term in current_terms):
            return True, "Query asks for current information"
        
        return False, "Sufficient context available"
    
    def critique_retrieval(self, query: str, retrieved_info: str) -> Tuple[float, str]:
        """
        Critique the quality of retrieved information
        Returns (relevance_score, reasoning)
        """
        # Simple relevance scoring
        query_words = set(query.lower().split())
        info_words = set(retrieved_info.lower().split())
        
        overlap = len(query_words.intersection(info_words))
        total_query_words = len(query_words)
        
        if total_query_words == 0:
            return 0.0, "Empty query"
        
        relevance = overlap / total_query_words
        
        if relevance > 0.5:
            return relevance, f"Good relevance: {overlap}/{total_query_words} query terms found"
        else:
            return relevance, f"Poor relevance: only {overlap}/{total_query_words} query terms found"
    
    def generate_response(self, query: str, context: str) -> str:
        """Generate response based on query and context"""
        return f"Based on the available information: {context[:200]}..."
    
    def reflect_on_response(self, query: str, response: str, context: str) -> Tuple[float, str, bool]:
        """
        Reflect on the quality of the generated response
        Returns (quality_score, reasoning, should_iterate)
        """
        # Simple quality assessment
        if len(response) < 20:
            return 0.3, "Response too short", True
        
        if "I don't know" in response or "insufficient" in response.lower():
            return 0.4, "Response indicates lack of information", True
        
        if len(context) > 100 and len(response) > 50:
            return 0.8, "Good length response with sufficient context", False
        
        return 0.6, "Adequate response", False
    
    def process_query(self, query: str, max_iterations: int = 3) -> Dict[str, Any]:
        """Process query using Self-RAG pattern"""
        print(f"🔄 Self-RAG Agent processing: {query}")
        
        context = ""
        iteration = 0
        reflections = []
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n--- Self-RAG Iteration {iteration} ---")
            
            # Step 1: Decide if retrieval is needed
            should_retrieve, retrieve_reasoning = self.should_retrieve(query, context)
            print(f"🤔 Should retrieve? {should_retrieve} - {retrieve_reasoning}")
            
            # Step 2: Retrieve if needed
            if should_retrieve:
                search_tool = self.tools.get("search_knowledge_base")
                if search_tool:
                    observation = search_tool.execute(query=query, top_k=3)
                    if observation.success:
                        retrieved_info = "\n".join(observation.data)
                        
                        # Step 3: Critique retrieval
                        relevance_score, critique_reasoning = self.critique_retrieval(query, retrieved_info)
                        print(f"📊 Retrieval relevance: {relevance_score:.2f} - {critique_reasoning}")
                        
                        if relevance_score > 0.3:  # Accept if reasonably relevant
                            context += retrieved_info + "\n"
            
            # Step 4: Generate response
            response = self.generate_response(query, context)
            print(f"💬 Generated response: {response[:100]}...")
            
            # Step 5: Reflect on response
            quality_score, reflection_reasoning, should_iterate = self.reflect_on_response(
                query, response, context
            )
            print(f"🎭 Response quality: {quality_score:.2f} - {reflection_reasoning}")
            
            reflection = {
                "iteration": iteration,
                "should_retrieve": should_retrieve,
                "retrieve_reasoning": retrieve_reasoning,
                "relevance_score": relevance_score if should_retrieve else None,
                "critique_reasoning": critique_reasoning if should_retrieve else None,
                "response": response,
                "quality_score": quality_score,
                "reflection_reasoning": reflection_reasoning,
                "should_iterate": should_iterate
            }
            reflections.append(reflection)
            
            if not should_iterate:
                print("✅ Response quality acceptable, stopping iteration")
                break
            
            print("🔄 Quality not sufficient, continuing iteration...")
        
        return {
            "response": response,
            "iterations": iteration,
            "reflections": reflections,
            "final_context": context
        }


def demo_agent_patterns():
    """Demonstrate different agentic RAG patterns"""
    print("🎭 Agentic RAG Patterns Demo")
    print("=" * 50)
    
    # Create mock tools
    tools = [
        MockSearchTool(),
        MockCalculatorTool()
    ]
    
    # Test queries
    queries = [
        "What is machine learning?",
        "Calculate 15 * 7 + 23",
        "How does deep learning work and what are its applications?"
    ]
    
    # Test ReAct Agent
    print("\n🤖 Testing ReAct Agent:")
    print("-" * 30)
    
    react_agent = ReActAgent(tools)
    for query in queries[:2]:  # Test first 2 queries
        print(f"\nQuery: {query}")
        result = react_agent.process_query(query)
        print(f"Response: {result['response']}")
        print(f"Iterations: {result['iterations']}")
    
    # Test Plan-and-Execute Agent
    print("\n\n📋 Testing Plan-and-Execute Agent:")
    print("-" * 40)
    
    plan_execute_agent = PlanAndExecuteAgent(tools)
    result = plan_execute_agent.process_query(queries[2])
    print(f"Response: {result['response']}")
    
    # Test Self-RAG Agent
    print("\n\n🔄 Testing Self-RAG Agent:")
    print("-" * 30)
    
    self_rag_agent = SelfRAGAgent(tools)
    result = self_rag_agent.process_query(queries[0])
    print(f"Final Response: {result['response']}")
    print(f"Total Iterations: {result['iterations']}")
    
    print("\n✅ Agent patterns demo complete!")
    print("💡 These patterns form the foundation for building sophisticated agentic RAG systems")


if __name__ == "__main__":
    demo_agent_patterns()
