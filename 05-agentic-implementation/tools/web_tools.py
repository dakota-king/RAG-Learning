"""
Web-related tools for agentic RAG system
"""

import os
import json
from typing import Dict, Any, List, Optional, Union
from urllib.parse import urlparse, urljoin
import time

from tools.base import BaseTool, ToolResult

try:
    import requests
    from bs4 import BeautifulSoup
    WEB_AVAILABLE = True
except ImportError:
    WEB_AVAILABLE = False


class WebScrapeTool(BaseTool):
    """
    Tool for scraping content from web pages
    """
    
    def __init__(self, timeout: int = 10, max_content_length: int = 10000):
        super().__init__()
        self.timeout = timeout
        self.max_content_length = max_content_length
        self.session = requests.Session() if WEB_AVAILABLE else None
        
        # Set user agent to avoid blocking
        if self.session:
            self.session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            })
    
    def get_name(self) -> str:
        return "web_scrape"
    
    def get_description(self) -> str:
        return "Extract text content from web pages by URL"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "url": {
                "type": "string",
                "description": "The URL of the web page to scrape",
                "required": True
            },
            "extract_type": {
                "type": "string",
                "description": "Type of content to extract",
                "required": False,
                "default": "text",
                "enum": ["text", "title", "links", "images", "all"]
            },
            "max_length": {
                "type": "integer",
                "description": "Maximum length of extracted content",
                "required": False,
                "default": 5000,
                "minimum": 100,
                "maximum": 50000
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        url = kwargs["url"]
        extract_type = kwargs.get("extract_type", "text")
        max_length = kwargs.get("max_length", 5000)
        
        if not WEB_AVAILABLE:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url},
                error="Web scraping dependencies not available (requests, beautifulsoup4)"
            )
        
        try:
            # Validate URL
            parsed_url = urlparse(url)
            if not parsed_url.scheme or not parsed_url.netloc:
                return ToolResult(
                    success=False,
                    data=None,
                    metadata={"tool": self.name, "url": url},
                    error="Invalid URL format"
                )
            
            # Make request
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract content based on type
            extracted_content = {}
            
            if extract_type in ["text", "all"]:
                text = soup.get_text()
                # Clean up text
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                clean_text = '\n'.join(chunk for chunk in chunks if chunk)
                
                # Truncate if too long
                if len(clean_text) > max_length:
                    clean_text = clean_text[:max_length] + "..."
                
                extracted_content["text"] = clean_text
            
            if extract_type in ["title", "all"]:
                title = soup.title.string if soup.title else "No title found"
                extracted_content["title"] = title.strip()
            
            if extract_type in ["links", "all"]:
                links = []
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    # Convert relative URLs to absolute
                    if href.startswith('/'):
                        href = urljoin(url, href)
                    links.append({
                        "url": href,
                        "text": link.get_text().strip()
                    })
                extracted_content["links"] = links[:20]  # Limit to 20 links
            
            if extract_type in ["images", "all"]:
                images = []
                for img in soup.find_all('img', src=True):
                    src = img['src']
                    # Convert relative URLs to absolute
                    if src.startswith('/'):
                        src = urljoin(url, src)
                    images.append({
                        "url": src,
                        "alt": img.get('alt', ''),
                        "title": img.get('title', '')
                    })
                extracted_content["images"] = images[:10]  # Limit to 10 images
            
            # Return appropriate data based on extract_type
            if extract_type == "all":
                data = extracted_content
            else:
                data = extracted_content.get(extract_type, "")
            
            return ToolResult(
                success=True,
                data=data,
                metadata={
                    "tool": self.name,
                    "url": url,
                    "extract_type": extract_type,
                    "content_length": len(str(data)),
                    "status_code": response.status_code
                }
            )
            
        except requests.exceptions.Timeout:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url},
                error=f"Request timed out after {self.timeout} seconds"
            )
        except requests.exceptions.RequestException as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url},
                error=f"Request failed: {str(e)}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url},
                error=f"Web scraping failed: {str(e)}"
            )


class APICallTool(BaseTool):
    """
    Tool for making HTTP API calls
    """
    
    def __init__(self, timeout: int = 10):
        super().__init__()
        self.timeout = timeout
        self.session = requests.Session() if WEB_AVAILABLE else None
    
    def get_name(self) -> str:
        return "api_call"
    
    def get_description(self) -> str:
        return "Make HTTP API calls to retrieve data from external services"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "url": {
                "type": "string",
                "description": "The API endpoint URL",
                "required": True
            },
            "method": {
                "type": "string",
                "description": "HTTP method to use",
                "required": False,
                "default": "GET",
                "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]
            },
            "headers": {
                "type": "object",
                "description": "HTTP headers to include",
                "required": False
            },
            "params": {
                "type": "object",
                "description": "Query parameters",
                "required": False
            },
            "data": {
                "type": "object",
                "description": "Request body data (for POST, PUT, PATCH)",
                "required": False
            },
            "json_response": {
                "type": "boolean",
                "description": "Whether to parse response as JSON",
                "required": False,
                "default": True
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        url = kwargs["url"]
        method = kwargs.get("method", "GET").upper()
        headers = kwargs.get("headers", {})
        params = kwargs.get("params", {})
        data = kwargs.get("data", {})
        json_response = kwargs.get("json_response", True)
        
        if not WEB_AVAILABLE:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url},
                error="API call dependencies not available (requests)"
            )
        
        try:
            # Prepare request
            request_kwargs = {
                "timeout": self.timeout,
                "headers": headers,
                "params": params
            }
            
            if method in ["POST", "PUT", "PATCH"] and data:
                if isinstance(data, dict):
                    request_kwargs["json"] = data
                else:
                    request_kwargs["data"] = data
            
            # Make request
            response = self.session.request(method, url, **request_kwargs)
            response.raise_for_status()
            
            # Parse response
            if json_response:
                try:
                    response_data = response.json()
                except json.JSONDecodeError:
                    response_data = response.text
            else:
                response_data = response.text
            
            return ToolResult(
                success=True,
                data=response_data,
                metadata={
                    "tool": self.name,
                    "url": url,
                    "method": method,
                    "status_code": response.status_code,
                    "response_length": len(str(response_data)),
                    "content_type": response.headers.get("content-type", "unknown")
                }
            )
            
        except requests.exceptions.HTTPError as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={
                    "tool": self.name,
                    "url": url,
                    "method": method,
                    "status_code": e.response.status_code if e.response else None
                },
                error=f"HTTP error: {str(e)}"
            )
        except requests.exceptions.Timeout:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url, "method": method},
                error=f"Request timed out after {self.timeout} seconds"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "url": url, "method": method},
                error=f"API call failed: {str(e)}"
            )


class WeatherTool(BaseTool):
    """
    Tool for getting weather information
    """
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self.api_key = api_key or os.getenv("OPENWEATHERMAP_API_KEY")
        self.base_url = "http://api.openweathermap.org/data/2.5"
    
    def get_name(self) -> str:
        return "weather"
    
    def get_description(self) -> str:
        return "Get current weather information for a location"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "location": {
                "type": "string",
                "description": "City name, state/country (e.g., 'New York, NY' or 'London, UK')",
                "required": True
            },
            "units": {
                "type": "string",
                "description": "Temperature units",
                "required": False,
                "default": "metric",
                "enum": ["metric", "imperial", "kelvin"]
            },
            "include_forecast": {
                "type": "boolean",
                "description": "Whether to include 5-day forecast",
                "required": False,
                "default": False
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        location = kwargs["location"]
        units = kwargs.get("units", "metric")
        include_forecast = kwargs.get("include_forecast", False)
        
        if not WEB_AVAILABLE:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "location": location},
                error="Weather API dependencies not available (requests)"
            )
        
        if not self.api_key:
            # Return mock weather data for demonstration
            return self._mock_weather_response(location, units, include_forecast)
        
        try:
            # Get current weather
            current_url = f"{self.base_url}/weather"
            params = {
                "q": location,
                "appid": self.api_key,
                "units": units
            }
            
            response = requests.get(current_url, params=params, timeout=10)
            response.raise_for_status()
            current_weather = response.json()
            
            result = {
                "location": f"{current_weather['name']}, {current_weather['sys']['country']}",
                "current": {
                    "temperature": current_weather["main"]["temp"],
                    "feels_like": current_weather["main"]["feels_like"],
                    "humidity": current_weather["main"]["humidity"],
                    "pressure": current_weather["main"]["pressure"],
                    "description": current_weather["weather"][0]["description"],
                    "wind_speed": current_weather["wind"]["speed"],
                    "visibility": current_weather.get("visibility", "N/A")
                },
                "units": units
            }
            
            # Add forecast if requested
            if include_forecast:
                forecast_url = f"{self.base_url}/forecast"
                forecast_response = requests.get(forecast_url, params=params, timeout=10)
                forecast_response.raise_for_status()
                forecast_data = forecast_response.json()
                
                # Process forecast (next 5 days, every 3 hours)
                forecast = []
                for item in forecast_data["list"][:8]:  # Next 24 hours
                    forecast.append({
                        "datetime": item["dt_txt"],
                        "temperature": item["main"]["temp"],
                        "description": item["weather"][0]["description"],
                        "humidity": item["main"]["humidity"]
                    })
                
                result["forecast"] = forecast
            
            return ToolResult(
                success=True,
                data=result,
                metadata={
                    "tool": self.name,
                    "location": location,
                    "units": units,
                    "include_forecast": include_forecast
                }
            )
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                error_msg = f"Location not found: {location}"
            elif e.response.status_code == 401:
                error_msg = "Invalid API key"
            else:
                error_msg = f"Weather API error: {str(e)}"
            
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "location": location},
                error=error_msg
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name, "location": location},
                error=f"Weather request failed: {str(e)}"
            )
    
    def _mock_weather_response(self, location: str, units: str, include_forecast: bool) -> ToolResult:
        """Return mock weather data for demonstration"""
        
        # Temperature based on units
        if units == "imperial":
            temp = 72
            temp_unit = "°F"
        elif units == "kelvin":
            temp = 295
            temp_unit = "K"
        else:  # metric
            temp = 22
            temp_unit = "°C"
        
        result = {
            "location": location,
            "current": {
                "temperature": temp,
                "feels_like": temp + 2,
                "humidity": 65,
                "pressure": 1013,
                "description": "partly cloudy",
                "wind_speed": 5.2,
                "visibility": 10000
            },
            "units": units,
            "note": "This is mock weather data for demonstration purposes"
        }
        
        if include_forecast:
            result["forecast"] = [
                {
                    "datetime": "2024-01-01 15:00:00",
                    "temperature": temp + 1,
                    "description": "sunny",
                    "humidity": 60
                },
                {
                    "datetime": "2024-01-01 18:00:00",
                    "temperature": temp - 2,
                    "description": "cloudy",
                    "humidity": 70
                }
            ]
        
        return ToolResult(
            success=True,
            data=result,
            metadata={
                "tool": self.name,
                "location": location,
                "units": units,
                "include_forecast": include_forecast,
                "mock_data": True
            }
        )
