"""
Calculation and mathematical tools for agentic RAG system
"""

import math
import statistics
from typing import Dict, Any, List, Union
import re
import ast
import operator

from tools.base import BaseTool, ToolResult


class CalculatorTool(BaseTool):
    """
    Tool for performing mathematical calculations
    """
    
    def __init__(self):
        super().__init__()
        # Safe operators for eval
        self.safe_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.Mod: operator.mod,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }
        
        # Safe functions
        self.safe_functions = {
            'abs': abs,
            'round': round,
            'min': min,
            'max': max,
            'sum': sum,
            'sqrt': math.sqrt,
            'pow': pow,
            'log': math.log,
            'log10': math.log10,
            'exp': math.exp,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'asin': math.asin,
            'acos': math.acos,
            'atan': math.atan,
            'pi': math.pi,
            'e': math.e,
        }
    
    def get_name(self) -> str:
        return "calculator"
    
    def get_description(self) -> str:
        return "Perform mathematical calculations including basic arithmetic, trigonometry, logarithms, and statistical operations"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate (e.g., '2 + 3 * 4', 'sqrt(16)', 'sin(pi/2)')",
                "required": True
            },
            "precision": {
                "type": "integer",
                "description": "Number of decimal places for the result",
                "required": False,
                "default": 6,
                "minimum": 0,
                "maximum": 15
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        expression = kwargs["expression"].strip()
        precision = kwargs.get("precision", 6)
        
        try:
            # Clean and validate expression
            cleaned_expr = self._clean_expression(expression)
            
            # Evaluate safely
            result = self._safe_eval(cleaned_expr)
            
            # Format result
            if isinstance(result, float):
                if precision == 0:
                    formatted_result = int(round(result))
                else:
                    formatted_result = round(result, precision)
            else:
                formatted_result = result
            
            return ToolResult(
                success=True,
                data=formatted_result,
                metadata={
                    "tool": self.name,
                    "original_expression": expression,
                    "cleaned_expression": cleaned_expr,
                    "result_type": type(formatted_result).__name__,
                    "precision": precision
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={
                    "tool": self.name,
                    "expression": expression,
                    "error_type": type(e).__name__
                },
                error=f"Calculation failed: {str(e)}"
            )
    
    def _clean_expression(self, expression: str) -> str:
        """Clean and normalize the mathematical expression"""
        # Remove whitespace
        expr = re.sub(r'\s+', '', expression)
        
        # Replace common mathematical notation
        expr = expr.replace('^', '**')  # Power operator
        expr = expr.replace('×', '*')   # Multiplication
        expr = expr.replace('÷', '/')   # Division
        
        # Handle implicit multiplication (e.g., 2(3+4) -> 2*(3+4))
        expr = re.sub(r'(\d)(\()', r'\1*\2', expr)
        expr = re.sub(r'(\))(\d)', r'\1*\2', expr)
        expr = re.sub(r'(\))(\()', r'\1*\2', expr)
        
        return expr
    
    def _safe_eval(self, expression: str) -> Union[int, float]:
        """Safely evaluate mathematical expression using AST"""
        try:
            # Parse the expression
            node = ast.parse(expression, mode='eval')
            return self._eval_node(node.body)
        except Exception as e:
            raise ValueError(f"Invalid expression: {expression}") from e
    
    def _eval_node(self, node) -> Union[int, float]:
        """Recursively evaluate AST nodes"""
        if isinstance(node, ast.Num):  # Number
            return node.n
        elif isinstance(node, ast.Constant):  # Python 3.8+
            return node.value
        elif isinstance(node, ast.BinOp):  # Binary operation
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op = self.safe_operators.get(type(node.op))
            if op:
                return op(left, right)
            else:
                raise ValueError(f"Unsupported operator: {type(node.op)}")
        elif isinstance(node, ast.UnaryOp):  # Unary operation
            operand = self._eval_node(node.operand)
            op = self.safe_operators.get(type(node.op))
            if op:
                return op(operand)
            else:
                raise ValueError(f"Unsupported unary operator: {type(node.op)}")
        elif isinstance(node, ast.Call):  # Function call
            func_name = node.func.id
            if func_name in self.safe_functions:
                args = [self._eval_node(arg) for arg in node.args]
                return self.safe_functions[func_name](*args)
            else:
                raise ValueError(f"Unsupported function: {func_name}")
        elif isinstance(node, ast.Name):  # Variable/constant name
            if node.id in self.safe_functions:
                return self.safe_functions[node.id]
            else:
                raise ValueError(f"Unsupported name: {node.id}")
        else:
            raise ValueError(f"Unsupported node type: {type(node)}")


class StatisticalTool(BaseTool):
    """
    Tool for performing statistical calculations on datasets
    """
    
    def get_name(self) -> str:
        return "statistics"
    
    def get_description(self) -> str:
        return "Perform statistical calculations on numerical datasets including mean, median, standard deviation, etc."
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "data": {
                "type": "array",
                "description": "Array of numerical values to analyze",
                "required": True
            },
            "operations": {
                "type": "array",
                "description": "Statistical operations to perform",
                "required": False,
                "default": ["mean", "median", "std"],
                "enum": ["mean", "median", "mode", "std", "variance", "min", "max", "range", "count", "sum"]
            },
            "precision": {
                "type": "integer",
                "description": "Number of decimal places for results",
                "required": False,
                "default": 4,
                "minimum": 0,
                "maximum": 15
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        data = kwargs["data"]
        operations = kwargs.get("operations", ["mean", "median", "std"])
        precision = kwargs.get("precision", 4)
        
        try:
            # Validate and convert data
            numeric_data = []
            for item in data:
                if isinstance(item, (int, float)):
                    numeric_data.append(float(item))
                else:
                    try:
                        numeric_data.append(float(item))
                    except (ValueError, TypeError):
                        return ToolResult(
                            success=False,
                            data=None,
                            metadata={"tool": self.name, "invalid_value": str(item)},
                            error=f"Non-numeric value found: {item}"
                        )
            
            if not numeric_data:
                return ToolResult(
                    success=False,
                    data=None,
                    metadata={"tool": self.name},
                    error="No valid numeric data provided"
                )
            
            # Calculate statistics
            results = {}
            
            for operation in operations:
                try:
                    if operation == "mean":
                        results["mean"] = round(statistics.mean(numeric_data), precision)
                    elif operation == "median":
                        results["median"] = round(statistics.median(numeric_data), precision)
                    elif operation == "mode":
                        try:
                            results["mode"] = round(statistics.mode(numeric_data), precision)
                        except statistics.StatisticsError:
                            results["mode"] = "No unique mode"
                    elif operation == "std":
                        if len(numeric_data) > 1:
                            results["std"] = round(statistics.stdev(numeric_data), precision)
                        else:
                            results["std"] = 0.0
                    elif operation == "variance":
                        if len(numeric_data) > 1:
                            results["variance"] = round(statistics.variance(numeric_data), precision)
                        else:
                            results["variance"] = 0.0
                    elif operation == "min":
                        results["min"] = round(min(numeric_data), precision)
                    elif operation == "max":
                        results["max"] = round(max(numeric_data), precision)
                    elif operation == "range":
                        results["range"] = round(max(numeric_data) - min(numeric_data), precision)
                    elif operation == "count":
                        results["count"] = len(numeric_data)
                    elif operation == "sum":
                        results["sum"] = round(sum(numeric_data), precision)
                    
                except Exception as e:
                    results[operation] = f"Error: {str(e)}"
            
            return ToolResult(
                success=True,
                data=results,
                metadata={
                    "tool": self.name,
                    "data_points": len(numeric_data),
                    "operations_performed": len([op for op in operations if op in results]),
                    "precision": precision
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "data_length": len(data) if data else 0},
                error=f"Statistical calculation failed: {str(e)}"
            )


class UnitConverterTool(BaseTool):
    """
    Tool for converting between different units of measurement
    """
    
    def __init__(self):
        super().__init__()
        
        # Conversion factors to base units
        self.conversions = {
            # Length (base: meter)
            "length": {
                "mm": 0.001,
                "cm": 0.01,
                "m": 1.0,
                "km": 1000.0,
                "in": 0.0254,
                "ft": 0.3048,
                "yd": 0.9144,
                "mi": 1609.344
            },
            # Weight (base: kilogram)
            "weight": {
                "mg": 0.000001,
                "g": 0.001,
                "kg": 1.0,
                "oz": 0.0283495,
                "lb": 0.453592,
                "ton": 1000.0
            },
            # Temperature (special handling needed)
            "temperature": {
                "celsius": "C",
                "fahrenheit": "F",
                "kelvin": "K"
            },
            # Volume (base: liter)
            "volume": {
                "ml": 0.001,
                "l": 1.0,
                "gal": 3.78541,
                "qt": 0.946353,
                "pt": 0.473176,
                "cup": 0.236588,
                "fl_oz": 0.0295735
            }
        }
    
    def get_name(self) -> str:
        return "unit_converter"
    
    def get_description(self) -> str:
        return "Convert between different units of measurement including length, weight, temperature, and volume"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "value": {
                "type": "float",
                "description": "The numerical value to convert",
                "required": True
            },
            "from_unit": {
                "type": "string",
                "description": "Source unit (e.g., 'km', 'lb', 'celsius', 'gal')",
                "required": True
            },
            "to_unit": {
                "type": "string",
                "description": "Target unit (e.g., 'm', 'kg', 'fahrenheit', 'l')",
                "required": True
            },
            "precision": {
                "type": "integer",
                "description": "Number of decimal places for the result",
                "required": False,
                "default": 4,
                "minimum": 0,
                "maximum": 15
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        value = kwargs["value"]
        from_unit = kwargs["from_unit"].lower()
        to_unit = kwargs["to_unit"].lower()
        precision = kwargs.get("precision", 4)
        
        try:
            # Find the category for both units
            from_category = None
            to_category = None
            
            for category, units in self.conversions.items():
                if from_unit in units:
                    from_category = category
                if to_unit in units:
                    to_category = category
            
            if not from_category:
                return ToolResult(
                    success=False,
                    data=None,
                    metadata={"tool": self.name, "from_unit": from_unit},
                    error=f"Unknown source unit: {from_unit}"
                )
            
            if not to_category:
                return ToolResult(
                    success=False,
                    data=None,
                    metadata={"tool": self.name, "to_unit": to_unit},
                    error=f"Unknown target unit: {to_unit}"
                )
            
            if from_category != to_category:
                return ToolResult(
                    success=False,
                    data=None,
                    metadata={"tool": self.name, "from_category": from_category, "to_category": to_category},
                    error=f"Cannot convert between {from_category} and {to_category}"
                )
            
            # Perform conversion
            if from_category == "temperature":
                result = self._convert_temperature(value, from_unit, to_unit)
            else:
                # Standard unit conversion
                from_factor = self.conversions[from_category][from_unit]
                to_factor = self.conversions[to_category][to_unit]
                result = value * from_factor / to_factor
            
            # Round result
            formatted_result = round(result, precision)
            
            return ToolResult(
                success=True,
                data=formatted_result,
                metadata={
                    "tool": self.name,
                    "original_value": value,
                    "from_unit": from_unit,
                    "to_unit": to_unit,
                    "category": from_category,
                    "precision": precision
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={
                    "tool": self.name,
                    "value": value,
                    "from_unit": from_unit,
                    "to_unit": to_unit
                },
                error=f"Unit conversion failed: {str(e)}"
            )
    
    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> float:
        """Convert temperature between different scales"""
        # Convert to Celsius first
        if from_unit == "celsius":
            celsius = value
        elif from_unit == "fahrenheit":
            celsius = (value - 32) * 5/9
        elif from_unit == "kelvin":
            celsius = value - 273.15
        else:
            raise ValueError(f"Unknown temperature unit: {from_unit}")
        
        # Convert from Celsius to target unit
        if to_unit == "celsius":
            return celsius
        elif to_unit == "fahrenheit":
            return celsius * 9/5 + 32
        elif to_unit == "kelvin":
            return celsius + 273.15
        else:
            raise ValueError(f"Unknown temperature unit: {to_unit}")
    
    def get_supported_units(self) -> Dict[str, List[str]]:
        """Get all supported units by category"""
        return {
            category: list(units.keys()) 
            for category, units in self.conversions.items()
        }
