"""
Base classes for agentic RAG tools
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import time
import json


@dataclass
class ToolResult:
    """Result of a tool execution"""
    success: bool
    data: Any
    metadata: Dict[str, Any]
    error: Optional[str] = None
    execution_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "success": self.success,
            "data": self.data,
            "metadata": self.metadata,
            "error": self.error,
            "execution_time": self.execution_time
        }
    
    def __str__(self) -> str:
        if self.success:
            return f"ToolResult(success=True, data={str(self.data)[:100]}...)"
        else:
            return f"ToolResult(success=False, error={self.error})"


class BaseTool(ABC):
    """
    Abstract base class for all agentic RAG tools
    """
    
    def __init__(self, name: Optional[str] = None):
        self.name = name or self.get_name()
        self._execution_count = 0
        self._total_execution_time = 0.0
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the unique name of this tool"""
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return a description of what this tool does"""
        pass
    
    @abstractmethod
    def get_parameters(self) -> Dict[str, Any]:
        """
        Return the parameters this tool accepts
        
        Format:
        {
            "param_name": {
                "type": "string|integer|float|boolean|array|object",
                "description": "Parameter description",
                "required": True|False,
                "default": default_value,  # optional
                "enum": [...],  # optional for string types
                "minimum": min_val,  # optional for numeric types
                "maximum": max_val   # optional for numeric types
            }
        }
        """
        pass
    
    @abstractmethod
    def _execute_impl(self, **kwargs) -> ToolResult:
        """
        Implementation of the tool execution
        This method should be implemented by subclasses
        """
        pass
    
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with given parameters
        This method handles validation, timing, and error handling
        """
        start_time = time.time()
        
        try:
            # Validate parameters
            validation_result = self._validate_parameters(kwargs)
            if not validation_result.success:
                return validation_result
            
            # Execute the tool
            result = self._execute_impl(**kwargs)
            
            # Update execution statistics
            execution_time = time.time() - start_time
            result.execution_time = execution_time
            
            self._execution_count += 1
            self._total_execution_time += execution_time
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "parameters": kwargs},
                error=f"Tool execution failed: {str(e)}",
                execution_time=execution_time
            )
    
    def _validate_parameters(self, params: Dict[str, Any]) -> ToolResult:
        """Validate input parameters against the schema"""
        schema = self.get_parameters()
        errors = []
        
        # Check required parameters
        for param_name, param_info in schema.items():
            if param_info.get("required", False) and param_name not in params:
                errors.append(f"Missing required parameter: {param_name}")
        
        # Check parameter types and constraints
        for param_name, value in params.items():
            if param_name not in schema:
                continue  # Allow extra parameters
            
            param_info = schema[param_name]
            expected_type = param_info.get("type", "any")
            
            # Type validation
            if not self._validate_type(value, expected_type):
                errors.append(f"Parameter {param_name} must be of type {expected_type}")
                continue
            
            # Enum validation
            if "enum" in param_info and value not in param_info["enum"]:
                errors.append(f"Parameter {param_name} must be one of {param_info['enum']}")
            
            # Numeric range validation
            if expected_type in ["integer", "float"]:
                if "minimum" in param_info and value < param_info["minimum"]:
                    errors.append(f"Parameter {param_name} must be >= {param_info['minimum']}")
                if "maximum" in param_info and value > param_info["maximum"]:
                    errors.append(f"Parameter {param_name} must be <= {param_info['maximum']}")
        
        if errors:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "validation_errors": errors},
                error=f"Parameter validation failed: {'; '.join(errors)}"
            )
        
        return ToolResult(success=True, data=None, metadata={})
    
    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """Validate that a value matches the expected type"""
        if expected_type == "any":
            return True
        elif expected_type == "string":
            return isinstance(value, str)
        elif expected_type == "integer":
            return isinstance(value, int)
        elif expected_type == "float":
            return isinstance(value, (int, float))
        elif expected_type == "boolean":
            return isinstance(value, bool)
        elif expected_type == "array":
            return isinstance(value, (list, tuple))
        elif expected_type == "object":
            return isinstance(value, dict)
        else:
            return True  # Unknown type, allow it
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the complete tool schema for LLM function calling"""
        return {
            "name": self.get_name(),
            "description": self.get_description(),
            "parameters": {
                "type": "object",
                "properties": self.get_parameters(),
                "required": [
                    name for name, info in self.get_parameters().items()
                    if info.get("required", False)
                ]
            }
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get execution statistics for this tool"""
        avg_time = (
            self._total_execution_time / self._execution_count 
            if self._execution_count > 0 else 0.0
        )
        
        return {
            "tool_name": self.name,
            "execution_count": self._execution_count,
            "total_execution_time": self._total_execution_time,
            "average_execution_time": avg_time
        }
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
    
    def __repr__(self) -> str:
        return self.__str__()


class MockTool(BaseTool):
    """
    Mock tool for testing and demonstration purposes
    """
    
    def __init__(self, name: str = "mock_tool", description: str = "A mock tool for testing"):
        super().__init__(name)
        self._description = description
    
    def get_name(self) -> str:
        return self.name
    
    def get_description(self) -> str:
        return self._description
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "input": {
                "type": "string",
                "description": "Input text to process",
                "required": True
            },
            "options": {
                "type": "object",
                "description": "Optional processing options",
                "required": False
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        input_text = kwargs.get("input", "")
        options = kwargs.get("options", {})
        
        # Mock processing
        result = f"Processed: {input_text}"
        if options:
            result += f" with options: {json.dumps(options)}"
        
        return ToolResult(
            success=True,
            data=result,
            metadata={
                "tool": self.name,
                "input_length": len(input_text),
                "options_provided": bool(options)
            }
        )
