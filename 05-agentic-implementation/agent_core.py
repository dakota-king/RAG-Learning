"""
Core agent implementations for agentic RAG system
"""

import time
import json
from typing import Dict, List, Any, Optional, Union, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from tools.base import BaseTool, ToolResult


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
    tool_name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "parameters": self.parameters,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "tool_name": self.tool_name
        }


@dataclass
class AgentStep:
    """Represents a single step in agent execution"""
    step_number: int
    state: AgentState
    action: Optional[AgentAction]
    result: Optional[ToolResult]
    reasoning: str
    timestamp: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_number": self.step_number,
            "state": self.state.value,
            "action": self.action.to_dict() if self.action else None,
            "result": self.result.to_dict() if self.result else None,
            "reasoning": self.reasoning,
            "timestamp": self.timestamp
        }


class BaseAgent(ABC):
    """
    Abstract base class for all agentic RAG agents
    """
    
    def __init__(self, tools: List[BaseTool], max_iterations: int = 10):
        self.tools = {tool.get_name(): tool for tool in tools}
        self.max_iterations = max_iterations
        self.execution_trace = []
        self.current_context = ""
        
    @abstractmethod
    def process_query(self, query: str, context: str = "") -> Dict[str, Any]:
        """Process a query and return results"""
        pass
    
    def get_tool_descriptions(self) -> str:
        """Get formatted descriptions of available tools"""
        descriptions = []
        for tool in self.tools.values():
            schema = tool.get_schema()
            descriptions.append(
                f"Tool: {schema['name']}\n"
                f"Description: {schema['description']}\n"
                f"Parameters: {json.dumps(schema['parameters'], indent=2)}"
            )
        return "\n\n".join(descriptions)
    
    def execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> ToolResult:
        """Execute a tool with given parameters"""
        if tool_name not in self.tools:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": tool_name, "available_tools": list(self.tools.keys())},
                error=f"Unknown tool: {tool_name}. Available tools: {', '.join(self.tools.keys())}"
            )
        
        tool = self.tools[tool_name]
        return tool.execute(**parameters)
    
    def add_step_to_trace(self, step: AgentStep):
        """Add a step to the execution trace"""
        self.execution_trace.append(step)
    
    def get_execution_trace(self) -> List[Dict[str, Any]]:
        """Get the complete execution trace"""
        return [step.to_dict() for step in self.execution_trace]
    
    def reset_trace(self):
        """Reset the execution trace"""
        self.execution_trace.clear()
        self.current_context = ""


class ReActAgent(BaseAgent):
    """
    Implementation of the ReAct (Reasoning + Acting) pattern
    """
    
    def __init__(self, tools: List[BaseTool], max_iterations: int = 10, llm_client=None):
        super().__init__(tools, max_iterations)
        self.llm_client = llm_client
    
    def process_query(self, query: str, context: str = "") -> Dict[str, Any]:
        """Process a query using the ReAct pattern"""
        print(f"🤖 ReAct Agent processing: {query[:100]}...")
        
        self.reset_trace()
        self.current_context = context
        iteration = 0
        
        while iteration < self.max_iterations:
            iteration += 1
            step_start_time = time.time()
            
            # Reasoning step
            print(f"\n--- Iteration {iteration} ---")
            
            # Decide what action to take
            action = self._decide_action(query, self.current_context, iteration)
            
            step = AgentStep(
                step_number=iteration,
                state=AgentState.REASONING,
                action=action,
                result=None,
                reasoning=action.reasoning,
                timestamp=step_start_time
            )
            
            print(f"🎯 Action: {action.action_type}")
            print(f"💡 Reasoning: {action.reasoning}")
            
            # Check if we should generate final response
            if action.action_type == "generate_response":
                response = self._generate_final_response(query, self.current_context)
                
                result = ToolResult(
                    success=True,
                    data=response,
                    metadata={"action": "generate_response", "iteration": iteration}
                )
                
                step.result = result
                step.state = AgentState.COMPLETE
                self.add_step_to_trace(step)
                
                print(f"✅ Generated final response")
                
                return {
                    "answer": response,
                    "trace": self.get_execution_trace(),
                    "iterations": iteration,
                    "success": True,
                    "context_length": len(self.current_context)
                }
            
            # Execute the action
            if action.tool_name:
                result = self.execute_tool(action.tool_name, action.parameters)
                step.result = result
                step.state = AgentState.ACTING
                
                print(f"👀 Tool result: {result.success}")
                
                if result.success:
                    # Update context with tool result
                    self._update_context_with_result(result)
                    print(f"📝 Updated context (length: {len(self.current_context)})")
                else:
                    print(f"❌ Tool execution failed: {result.error}")
                    step.state = AgentState.ERROR
            
            self.add_step_to_trace(step)
            
            # Check if we failed and should stop
            if step.state == AgentState.ERROR:
                break
        
        # If we reach here, we've hit max iterations
        fallback_response = f"I've reached the maximum number of iterations ({self.max_iterations}) while processing your query. Based on the information I've gathered so far: {self.current_context[:500]}..."
        
        return {
            "answer": fallback_response,
            "trace": self.get_execution_trace(),
            "iterations": iteration,
            "success": False,
            "error": "Maximum iterations reached",
            "context_length": len(self.current_context)
        }
    
    def _decide_action(self, query: str, context: str, iteration: int) -> AgentAction:
        """
        Decide what action to take next
        In a production system, this would use an LLM
        """
        # Simple rule-based decision making for demonstration
        
        # If we have sufficient context, generate response
        if len(context) > 100 and iteration > 2:
            return AgentAction(
                action_type="generate_response",
                parameters={"query": query, "context": context},
                reasoning="Have sufficient context to generate a comprehensive response",
                confidence=0.8
            )
        
        # Check for mathematical expressions
        if any(op in query for op in ["+", "-", "*", "/", "calculate", "compute"]) or any(word in query.lower() for word in ["what is", "equals"]):
            # Extract mathematical expression (simplified)
            import re
            # Look for mathematical patterns
            math_pattern = r'[\d\+\-\*/\(\)\.\s\^]+'
            matches = re.findall(math_pattern, query)
            if matches:
                # Take the longest match as it's likely the full expression
                expression = max(matches, key=len).strip()
            else:
                # Try to extract from "what is X" pattern
                what_is_pattern = r'what is (.+?)[\?\.]'
                what_match = re.search(what_is_pattern, query.lower())
                expression = what_match.group(1) if what_match else query
            
            return AgentAction(
                action_type="use_tool",
                parameters={"expression": expression},
                reasoning=f"Query contains mathematical elements, using calculator to evaluate: {expression}",
                confidence=0.9,
                tool_name="calculator"
            )
        
        # Check for statistical analysis
        if any(word in query.lower() for word in ["mean", "average", "median", "standard deviation", "std", "statistics", "analyze"]) and ("[" in query or "numbers" in query.lower()):
            # Try to extract numbers from the query
            import re
            numbers_pattern = r'\[([^\]]+)\]'
            numbers_match = re.search(numbers_pattern, query)
            if numbers_match:
                try:
                    numbers_str = numbers_match.group(1)
                    numbers = [float(x.strip()) for x in numbers_str.split(',')]
                    operations = []
                    if "mean" in query.lower() or "average" in query.lower():
                        operations.append("mean")
                    if "std" in query.lower() or "standard deviation" in query.lower():
                        operations.append("std")
                    if "median" in query.lower():
                        operations.append("median")
                    if not operations:
                        operations = ["mean", "std"]
                    
                    return AgentAction(
                        action_type="use_tool",
                        parameters={"data": numbers, "operations": operations},
                        reasoning=f"Query asks for statistical analysis of numbers: {numbers}",
                        confidence=0.8,
                        tool_name="statistics"
                    )
                except:
                    pass
        
        # Check for unit conversion
        if any(word in query.lower() for word in ["convert", "conversion", "to", "from"]):
            # Try to parse conversion request
            import re
            # Pattern: convert X unit1 to unit2
            convert_pattern = r'convert\s+(\d+(?:\.\d+)?)\s+(\w+)\s+to\s+(\w+)'
            match = re.search(convert_pattern, query.lower())
            if match:
                value, from_unit, to_unit = match.groups()
                return AgentAction(
                    action_type="use_tool",
                    parameters={"value": float(value), "from_unit": from_unit, "to_unit": to_unit},
                    reasoning=f"Query asks to convert {value} {from_unit} to {to_unit}",
                    confidence=0.8,
                    tool_name="unit_converter"
                )
        
        # Check for text analysis
        if any(word in query.lower() for word in ["analyze", "sentiment", "text analysis"]) and ("'" in query or '"' in query):
            # Extract text to analyze
            import re
            text_pattern = r'[\'"]([^\'"]+)[\'"]'
            text_match = re.search(text_pattern, query)
            if text_match:
                text_to_analyze = text_match.group(1)
                analysis_type = "sentiment" if "sentiment" in query.lower() else "basic"
                
                return AgentAction(
                    action_type="use_tool",
                    parameters={"text": text_to_analyze, "analysis_type": analysis_type},
                    reasoning=f"Query asks for text analysis of: {text_to_analyze[:50]}...",
                    confidence=0.8,
                    tool_name="text_analysis"
                )
        
        # Check if vector search is available
        if "vector_search" in self.tools:
            return AgentAction(
                action_type="use_tool",
                parameters={"query": query, "top_k": 3},
                reasoning="Need to search for relevant information to answer the query",
                confidence=0.6,
                tool_name="vector_search"
            )
        
        # Fallback: try to answer directly
        return AgentAction(
            action_type="generate_response",
            parameters={"query": query, "context": context},
            reasoning="No specific tool pattern detected, generating direct response",
            confidence=0.5
        )
    
    def _update_context_with_result(self, result: ToolResult):
        """Update the current context with tool result"""
        if result.data:
            if isinstance(result.data, list):
                # Handle search results
                for item in result.data:
                    if isinstance(item, dict) and "text" in item:
                        self.current_context += f"\n{item['text']}"
                    else:
                        self.current_context += f"\n{str(item)}"
            else:
                self.current_context += f"\n{str(result.data)}"
    
    def _generate_final_response(self, query: str, context: str) -> str:
        """Generate the final response based on query and context"""
        if self.llm_client:
            # Use LLM to generate response (would implement actual LLM call)
            return f"Based on the available information: {context[:300]}..."
        else:
            # Simple template-based response
            if context:
                return f"Based on the information I found: {context[:400]}... This appears to answer your question about: {query}"
            else:
                return f"I apologize, but I couldn't find sufficient information to answer your question: {query}"


class PlanExecuteAgent(BaseAgent):
    """
    Implementation of the Plan-and-Execute pattern
    """
    
    def __init__(self, tools: List[BaseTool], max_iterations: int = 10, llm_client=None):
        super().__init__(tools, max_iterations)
        self.llm_client = llm_client
        self.current_plan = []
    
    def process_query(self, query: str, context: str = "") -> Dict[str, Any]:
        """Process query using plan-and-execute pattern"""
        print(f"📋 Plan-and-Execute Agent processing: {query[:100]}...")
        
        self.reset_trace()
        self.current_context = context
        
        # Planning phase
        print("\n🎯 Planning Phase:")
        plan = self._create_plan(query)
        self.current_plan = plan
        
        for i, step in enumerate(plan, 1):
            print(f"  Step {i}: {step['description']}")
        
        # Execution phase
        print("\n⚡ Execution Phase:")
        execution_results = self._execute_plan(plan)
        
        # Extract final response
        if execution_results:
            final_result = execution_results[-1]
            response = final_result.get("result", "Failed to generate response") if final_result.get("success") else "Execution failed"
        else:
            response = "No execution results available"
        
        return {
            "answer": response,
            "plan": plan,
            "execution_results": [result for result in execution_results if result],
            "trace": self.get_execution_trace(),
            "success": bool(execution_results and execution_results[-1].get("success")),
            "context_length": len(self.current_context)
        }
    
    def _create_plan(self, query: str) -> List[Dict[str, Any]]:
        """
        Create a plan to answer the query
        In production, this would use an LLM for planning
        """
        plan = []
        
        # Simple rule-based planning
        if any(word in query.lower() for word in ["calculate", "compute", "math"]):
            plan.append({
                "step": 1,
                "action": "calculator",
                "description": "Perform mathematical calculation",
                "parameters": {"expression": query},  # Would extract properly
                "tool_name": "calculator"
            })
        
        if any(word in query.lower() for word in ["what", "how", "why", "explain", "tell me"]):
            plan.append({
                "step": len(plan) + 1,
                "action": "search",
                "description": "Search for relevant information",
                "parameters": {"query": query, "top_k": 5},
                "tool_name": "vector_search"
            })
        
        if any(word in query.lower() for word in ["analyze", "compare", "statistics"]):
            plan.append({
                "step": len(plan) + 1,
                "action": "analyze",
                "description": "Perform statistical analysis",
                "parameters": {"data": [1, 2, 3, 4, 5], "operations": ["mean", "std"]},  # Would extract from context
                "tool_name": "statistics"
            })
        
        # Always end with synthesis
        plan.append({
            "step": len(plan) + 1,
            "action": "synthesize",
            "description": "Synthesize information into final response",
            "parameters": {"query": query},
            "tool_name": None
        })
        
        return plan
    
    def _execute_plan(self, plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute the created plan"""
        results = []
        
        for step in plan:
            step_start_time = time.time()
            print(f"\n📋 Executing Step {step['step']}: {step['description']}")
            
            if step["action"] == "synthesize":
                # Final synthesis step
                response = self._synthesize_response(step["parameters"]["query"])
                result = {
                    "step": step["step"],
                    "result": response,
                    "success": True,
                    "execution_time": time.time() - step_start_time
                }
                results.append(result)
                
                # Add to trace
                agent_step = AgentStep(
                    step_number=step["step"],
                    state=AgentState.GENERATING,
                    action=AgentAction(
                        action_type="synthesize",
                        parameters=step["parameters"],
                        reasoning="Synthesizing final response from gathered information"
                    ),
                    result=ToolResult(success=True, data=response, metadata={"step": step["step"]}),
                    reasoning="Final synthesis step",
                    timestamp=step_start_time
                )
                self.add_step_to_trace(agent_step)
                break
            
            # Execute tool
            tool_name = step["tool_name"]
            if tool_name and tool_name in self.tools:
                tool_result = self.execute_tool(tool_name, step["parameters"])
                
                result = {
                    "step": step["step"],
                    "result": tool_result.data,
                    "success": tool_result.success,
                    "error": tool_result.error,
                    "execution_time": tool_result.execution_time
                }
                results.append(result)
                
                # Add to trace
                agent_step = AgentStep(
                    step_number=step["step"],
                    state=AgentState.ACTING,
                    action=AgentAction(
                        action_type="use_tool",
                        parameters=step["parameters"],
                        reasoning=step["description"],
                        tool_name=tool_name
                    ),
                    result=tool_result,
                    reasoning=step["description"],
                    timestamp=step_start_time
                )
                self.add_step_to_trace(agent_step)
                
                # Update context if successful
                if tool_result.success:
                    self._update_context_with_result(tool_result)
            else:
                result = {
                    "step": step["step"],
                    "result": None,
                    "success": False,
                    "error": f"Unknown tool: {tool_name}",
                    "execution_time": time.time() - step_start_time
                }
                results.append(result)
        
        return results
    
    def _synthesize_response(self, query: str) -> str:
        """Synthesize final response from gathered context"""
        if self.current_context:
            return f"Based on the information I've gathered: {self.current_context[:400]}... This addresses your question: {query}"
        else:
            return f"I was unable to gather sufficient information to fully answer your question: {query}"
    
    def _update_context_with_result(self, result: ToolResult):
        """Update context with tool result (same as ReAct agent)"""
        if result.data:
            if isinstance(result.data, list):
                for item in result.data:
                    if isinstance(item, dict) and "text" in item:
                        self.current_context += f"\n{item['text']}"
                    else:
                        self.current_context += f"\n{str(item)}"
            else:
                self.current_context += f"\n{str(result.data)}"


class SelfRAGAgent(BaseAgent):
    """
    Implementation of Self-RAG (Self-Reflective RAG) pattern
    """
    
    def __init__(self, tools: List[BaseTool], max_iterations: int = 5, llm_client=None):
        super().__init__(tools, max_iterations)
        self.llm_client = llm_client
        self.reflection_history = []
    
    def process_query(self, query: str, context: str = "") -> Dict[str, Any]:
        """Process query using Self-RAG pattern"""
        print(f"🔄 Self-RAG Agent processing: {query[:100]}...")
        
        self.reset_trace()
        self.current_context = context
        iteration = 0
        
        while iteration < self.max_iterations:
            iteration += 1
            step_start_time = time.time()
            print(f"\n--- Self-RAG Iteration {iteration} ---")
            
            # Step 1: Decide if retrieval is needed
            should_retrieve, retrieve_reasoning = self._should_retrieve(query, self.current_context)
            print(f"🤔 Should retrieve? {should_retrieve} - {retrieve_reasoning}")
            
            relevance_score = None
            critique_reasoning = None
            
            # Step 2: Retrieve if needed
            if should_retrieve:
                retrieval_result = self.execute_tool("vector_search", {"query": query, "top_k": 3})
                
                if retrieval_result.success and retrieval_result.data:
                    retrieved_info = "\n".join([
                        item.get("text", "") for item in retrieval_result.data 
                        if isinstance(item, dict) and "text" in item
                    ])
                    
                    # Step 3: Critique retrieval
                    relevance_score, critique_reasoning = self._critique_retrieval(query, retrieved_info)
                    print(f"📊 Retrieval relevance: {relevance_score:.2f} - {critique_reasoning}")
                    
                    if relevance_score > 0.3:  # Accept if reasonably relevant
                        self.current_context += retrieved_info + "\n"
            
            # Step 4: Generate response
            response = self._generate_response(query, self.current_context)
            print(f"💬 Generated response: {response[:100]}...")
            
            # Step 5: Reflect on response
            quality_score, reflection_reasoning, should_iterate = self._reflect_on_response(
                query, response, self.current_context
            )
            print(f"🎭 Response quality: {quality_score:.2f} - {reflection_reasoning}")
            
            # Record reflection
            reflection = {
                "iteration": iteration,
                "should_retrieve": should_retrieve,
                "retrieve_reasoning": retrieve_reasoning,
                "relevance_score": relevance_score,
                "critique_reasoning": critique_reasoning,
                "response": response,
                "quality_score": quality_score,
                "reflection_reasoning": reflection_reasoning,
                "should_iterate": should_iterate
            }
            self.reflection_history.append(reflection)
            
            # Add to execution trace
            agent_step = AgentStep(
                step_number=iteration,
                state=AgentState.VALIDATING,
                action=AgentAction(
                    action_type="self_reflect",
                    parameters={
                        "should_retrieve": should_retrieve,
                        "quality_score": quality_score
                    },
                    reasoning=reflection_reasoning
                ),
                result=ToolResult(
                    success=True,
                    data={"response": response, "quality_score": quality_score},
                    metadata=reflection
                ),
                reasoning=f"Self-reflection iteration {iteration}",
                timestamp=step_start_time
            )
            self.add_step_to_trace(agent_step)
            
            if not should_iterate:
                print("✅ Response quality acceptable, stopping iteration")
                return {
                    "answer": response,
                    "iterations": iteration,
                    "reflections": self.reflection_history,
                    "trace": self.get_execution_trace(),
                    "success": True,
                    "final_quality_score": quality_score,
                    "context_length": len(self.current_context)
                }
            
            print("🔄 Quality not sufficient, continuing iteration...")
        
        # Return best response if max iterations reached
        best_reflection = max(self.reflection_history, key=lambda x: x["quality_score"])
        
        return {
            "answer": best_reflection["response"],
            "iterations": iteration,
            "reflections": self.reflection_history,
            "trace": self.get_execution_trace(),
            "success": False,
            "error": "Maximum iterations reached",
            "final_quality_score": best_reflection["quality_score"],
            "context_length": len(self.current_context)
        }
    
    def _should_retrieve(self, query: str, context: str) -> Tuple[bool, str]:
        """Decide whether retrieval is needed"""
        if len(context) < 50:
            return True, "Context is too short, need more information"
        
        # Check for current/recent information needs
        current_terms = ["today", "now", "recent", "latest", "current", "2024", "2023"]
        if any(term in query.lower() for term in current_terms):
            return True, "Query asks for current/recent information"
        
        # Check for specific factual questions
        question_words = ["what", "when", "where", "who", "how", "why"]
        if any(word in query.lower() for word in question_words):
            return True, "Query is a factual question requiring information retrieval"
        
        return False, "Sufficient context available"
    
    def _critique_retrieval(self, query: str, retrieved_info: str) -> Tuple[float, str]:
        """Critique the quality of retrieved information"""
        if not retrieved_info:
            return 0.0, "No information retrieved"
        
        # Simple relevance scoring based on term overlap
        query_words = set(query.lower().split())
        info_words = set(retrieved_info.lower().split())
        
        if not query_words:
            return 0.0, "Empty query"
        
        overlap = len(query_words.intersection(info_words))
        relevance = overlap / len(query_words)
        
        if relevance > 0.5:
            return relevance, f"Good relevance: {overlap}/{len(query_words)} query terms found"
        elif relevance > 0.2:
            return relevance, f"Moderate relevance: {overlap}/{len(query_words)} query terms found"
        else:
            return relevance, f"Poor relevance: only {overlap}/{len(query_words)} query terms found"
    
    def _generate_response(self, query: str, context: str) -> str:
        """Generate response based on query and context"""
        if context:
            return f"Based on the available information: {context[:300]}..."
        else:
            return f"I don't have sufficient information to answer: {query}"
    
    def _reflect_on_response(self, query: str, response: str, context: str) -> Tuple[float, str, bool]:
        """Reflect on the quality of the generated response"""
        # Simple quality assessment
        if len(response) < 20:
            return 0.3, "Response too short", True
        
        if "don't have" in response.lower() or "insufficient" in response.lower():
            return 0.4, "Response indicates lack of information", True
        
        if "I don't know" in response:
            return 0.3, "Response admits lack of knowledge", True
        
        if len(context) > 100 and len(response) > 50:
            return 0.8, "Good length response with sufficient context", False
        
        if len(response) > 100:
            return 0.7, "Adequate response length", False
        
        return 0.5, "Moderate response quality", True
