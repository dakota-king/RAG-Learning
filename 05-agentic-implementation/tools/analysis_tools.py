"""
Data analysis tools for agentic RAG system
"""

import re
import json
from typing import Dict, Any, List, Optional, Union
from collections import Counter
import statistics

from tools.base import BaseTool, ToolResult

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


class DataAnalysisTool(BaseTool):
    """
    Tool for analyzing structured data
    """
    
    def get_name(self) -> str:
        return "data_analysis"
    
    def get_description(self) -> str:
        return "Analyze structured data including CSV data, JSON arrays, and perform statistical operations"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "data": {
                "type": "array",
                "description": "Array of data to analyze (can be numbers, objects, or mixed)",
                "required": True
            },
            "analysis_type": {
                "type": "string",
                "description": "Type of analysis to perform",
                "required": False,
                "default": "summary",
                "enum": ["summary", "statistics", "distribution", "correlation", "trends"]
            },
            "columns": {
                "type": "array",
                "description": "Specific columns to analyze (for object data)",
                "required": False
            },
            "group_by": {
                "type": "string",
                "description": "Column to group data by",
                "required": False
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        data = kwargs["data"]
        analysis_type = kwargs.get("analysis_type", "summary")
        columns = kwargs.get("columns", [])
        group_by = kwargs.get("group_by")
        
        if not data:
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name},
                error="No data provided for analysis"
            )
        
        try:
            # Convert to DataFrame if possible and beneficial
            df = None
            if PANDAS_AVAILABLE and isinstance(data[0], dict):
                try:
                    df = pd.DataFrame(data)
                except Exception:
                    pass  # Fall back to manual analysis
            
            # Perform analysis based on type
            if analysis_type == "summary":
                result = self._analyze_summary(data, df, columns)
            elif analysis_type == "statistics":
                result = self._analyze_statistics(data, df, columns)
            elif analysis_type == "distribution":
                result = self._analyze_distribution(data, df, columns)
            elif analysis_type == "correlation":
                result = self._analyze_correlation(data, df, columns)
            elif analysis_type == "trends":
                result = self._analyze_trends(data, df, columns)
            else:
                result = {"error": f"Unknown analysis type: {analysis_type}"}
            
            # Apply grouping if specified
            if group_by and df is not None and group_by in df.columns:
                result = self._apply_grouping(result, df, group_by)
            
            return ToolResult(
                success=True,
                data=result,
                metadata={
                    "tool": self.name,
                    "analysis_type": analysis_type,
                    "data_points": len(data),
                    "columns_analyzed": columns or "all",
                    "pandas_used": df is not None
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={
                    "tool": self.name,
                    "analysis_type": analysis_type,
                    "data_points": len(data) if data else 0
                },
                error=f"Data analysis failed: {str(e)}"
            )
    
    def _analyze_summary(self, data: List[Any], df: Optional['pd.DataFrame'], columns: List[str]) -> Dict[str, Any]:
        """Provide summary statistics of the data"""
        summary = {
            "total_records": len(data),
            "data_types": {},
            "missing_values": {},
            "unique_values": {}
        }
        
        if df is not None:
            # Use pandas for structured data
            target_columns = columns if columns else df.columns.tolist()
            
            for col in target_columns:
                if col in df.columns:
                    series = df[col]
                    summary["data_types"][col] = str(series.dtype)
                    summary["missing_values"][col] = series.isnull().sum()
                    summary["unique_values"][col] = series.nunique()
                    
                    # Add basic stats for numeric columns
                    if pd.api.types.is_numeric_dtype(series):
                        summary[f"{col}_stats"] = {
                            "mean": round(series.mean(), 4) if not series.empty else None,
                            "median": round(series.median(), 4) if not series.empty else None,
                            "min": series.min(),
                            "max": series.max(),
                            "std": round(series.std(), 4) if not series.empty else None
                        }
        else:
            # Manual analysis for simple data
            if all(isinstance(x, (int, float)) for x in data):
                # Numeric data
                summary["data_types"]["values"] = "numeric"
                summary["missing_values"]["values"] = sum(1 for x in data if x is None)
                summary["unique_values"]["values"] = len(set(data))
                summary["numeric_stats"] = {
                    "mean": round(statistics.mean(data), 4),
                    "median": round(statistics.median(data), 4),
                    "min": min(data),
                    "max": max(data),
                    "std": round(statistics.stdev(data), 4) if len(data) > 1 else 0
                }
            else:
                # Mixed or string data
                types = Counter(type(x).__name__ for x in data)
                summary["data_types"] = dict(types)
                summary["sample_values"] = data[:5]  # First 5 values as sample
        
        return summary
    
    def _analyze_statistics(self, data: List[Any], df: Optional['pd.DataFrame'], columns: List[str]) -> Dict[str, Any]:
        """Perform detailed statistical analysis"""
        stats = {}
        
        if df is not None:
            target_columns = columns if columns else df.select_dtypes(include=[np.number]).columns.tolist() if NUMPY_AVAILABLE else []
            
            for col in target_columns:
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                    series = df[col].dropna()
                    if not series.empty:
                        stats[col] = {
                            "count": len(series),
                            "mean": round(series.mean(), 4),
                            "median": round(series.median(), 4),
                            "mode": series.mode().iloc[0] if not series.mode().empty else None,
                            "std": round(series.std(), 4),
                            "variance": round(series.var(), 4),
                            "min": series.min(),
                            "max": series.max(),
                            "range": series.max() - series.min(),
                            "quartiles": {
                                "q1": round(series.quantile(0.25), 4),
                                "q2": round(series.quantile(0.5), 4),
                                "q3": round(series.quantile(0.75), 4)
                            },
                            "skewness": round(series.skew(), 4),
                            "kurtosis": round(series.kurtosis(), 4)
                        }
        else:
            # Simple numeric analysis
            numeric_data = [x for x in data if isinstance(x, (int, float))]
            if numeric_data:
                stats["numeric_analysis"] = {
                    "count": len(numeric_data),
                    "mean": round(statistics.mean(numeric_data), 4),
                    "median": round(statistics.median(numeric_data), 4),
                    "std": round(statistics.stdev(numeric_data), 4) if len(numeric_data) > 1 else 0,
                    "min": min(numeric_data),
                    "max": max(numeric_data),
                    "range": max(numeric_data) - min(numeric_data)
                }
        
        return stats
    
    def _analyze_distribution(self, data: List[Any], df: Optional['pd.DataFrame'], columns: List[str]) -> Dict[str, Any]:
        """Analyze data distribution"""
        distribution = {}
        
        if df is not None:
            target_columns = columns if columns else df.columns.tolist()
            
            for col in target_columns:
                if col in df.columns:
                    series = df[col].dropna()
                    if pd.api.types.is_numeric_dtype(series):
                        # Numeric distribution
                        distribution[col] = {
                            "type": "numeric",
                            "histogram": self._create_histogram(series.tolist()),
                            "percentiles": {
                                f"p{p}": round(series.quantile(p/100), 4)
                                for p in [10, 25, 50, 75, 90, 95, 99]
                            }
                        }
                    else:
                        # Categorical distribution
                        value_counts = series.value_counts()
                        distribution[col] = {
                            "type": "categorical",
                            "value_counts": value_counts.head(10).to_dict(),
                            "top_values": value_counts.head(5).index.tolist()
                        }
        else:
            # Simple distribution analysis
            if all(isinstance(x, (int, float)) for x in data):
                distribution["values"] = {
                    "type": "numeric",
                    "histogram": self._create_histogram(data)
                }
            else:
                # Count occurrences
                counts = Counter(data)
                distribution["values"] = {
                    "type": "categorical",
                    "value_counts": dict(counts.most_common(10)),
                    "unique_count": len(counts)
                }
        
        return distribution
    
    def _analyze_correlation(self, data: List[Any], df: Optional['pd.DataFrame'], columns: List[str]) -> Dict[str, Any]:
        """Analyze correlations between numeric columns"""
        if df is None or not PANDAS_AVAILABLE:
            return {"error": "Correlation analysis requires structured data with pandas"}
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist() if NUMPY_AVAILABLE else []
        if columns:
            numeric_columns = [col for col in columns if col in numeric_columns]
        
        if len(numeric_columns) < 2:
            return {"error": "Need at least 2 numeric columns for correlation analysis"}
        
        correlation_matrix = df[numeric_columns].corr()
        
        # Find strong correlations
        strong_correlations = []
        for i in range(len(numeric_columns)):
            for j in range(i+1, len(numeric_columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:  # Strong correlation threshold
                    strong_correlations.append({
                        "column1": numeric_columns[i],
                        "column2": numeric_columns[j],
                        "correlation": round(corr_value, 4),
                        "strength": "strong" if abs(corr_value) > 0.7 else "moderate"
                    })
        
        return {
            "correlation_matrix": correlation_matrix.round(4).to_dict(),
            "strong_correlations": strong_correlations,
            "columns_analyzed": numeric_columns
        }
    
    def _analyze_trends(self, data: List[Any], df: Optional['pd.DataFrame'], columns: List[str]) -> Dict[str, Any]:
        """Analyze trends in the data"""
        trends = {}
        
        if df is not None:
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist() if NUMPY_AVAILABLE else []
            if columns:
                numeric_columns = [col for col in columns if col in numeric_columns]
            
            for col in numeric_columns:
                series = df[col].dropna()
                if len(series) > 1:
                    # Simple trend analysis
                    values = series.tolist()
                    trend_direction = "increasing" if values[-1] > values[0] else "decreasing"
                    
                    # Calculate simple moving average if enough data points
                    if len(values) >= 5:
                        window = min(5, len(values) // 2)
                        moving_avg = [
                            sum(values[i:i+window]) / window 
                            for i in range(len(values) - window + 1)
                        ]
                        trend_strength = abs(moving_avg[-1] - moving_avg[0]) / (max(values) - min(values)) if max(values) != min(values) else 0
                    else:
                        trend_strength = abs(values[-1] - values[0]) / (max(values) - min(values)) if max(values) != min(values) else 0
                    
                    trends[col] = {
                        "direction": trend_direction,
                        "strength": round(trend_strength, 4),
                        "start_value": values[0],
                        "end_value": values[-1],
                        "change": round(values[-1] - values[0], 4),
                        "percent_change": round(((values[-1] - values[0]) / values[0] * 100), 2) if values[0] != 0 else 0
                    }
        
        return trends
    
    def _create_histogram(self, values: List[Union[int, float]], bins: int = 10) -> Dict[str, List]:
        """Create a simple histogram"""
        if not values:
            return {"bins": [], "counts": []}
        
        min_val, max_val = min(values), max(values)
        if min_val == max_val:
            return {"bins": [min_val], "counts": [len(values)]}
        
        bin_width = (max_val - min_val) / bins
        bin_edges = [min_val + i * bin_width for i in range(bins + 1)]
        counts = [0] * bins
        
        for value in values:
            bin_index = min(int((value - min_val) / bin_width), bins - 1)
            counts[bin_index] += 1
        
        return {
            "bins": [round(edge, 4) for edge in bin_edges],
            "counts": counts
        }
    
    def _apply_grouping(self, result: Dict[str, Any], df: 'pd.DataFrame', group_by: str) -> Dict[str, Any]:
        """Apply grouping to analysis results"""
        grouped_result = {"grouped_by": group_by, "groups": {}}
        
        for group_name, group_df in df.groupby(group_by):
            # Simplified group analysis
            grouped_result["groups"][str(group_name)] = {
                "count": len(group_df),
                "summary": f"Group '{group_name}' has {len(group_df)} records"
            }
        
        grouped_result["original_analysis"] = result
        return grouped_result


class TextAnalysisTool(BaseTool):
    """
    Tool for analyzing text content
    """
    
    def get_name(self) -> str:
        return "text_analysis"
    
    def get_description(self) -> str:
        return "Analyze text content including word count, sentiment, readability, and extract key information"
    
    def get_parameters(self) -> Dict[str, Any]:
        return {
            "text": {
                "type": "string",
                "description": "Text content to analyze",
                "required": True
            },
            "analysis_type": {
                "type": "string",
                "description": "Type of text analysis to perform",
                "required": False,
                "default": "basic",
                "enum": ["basic", "detailed", "sentiment", "keywords", "readability", "entities"]
            },
            "language": {
                "type": "string",
                "description": "Language of the text",
                "required": False,
                "default": "en"
            }
        }
    
    def _execute_impl(self, **kwargs) -> ToolResult:
        text = kwargs["text"]
        analysis_type = kwargs.get("analysis_type", "basic")
        language = kwargs.get("language", "en")
        
        if not text or not text.strip():
            return ToolResult(
                success=False,
                data=None,
                metadata={"tool": self.name},
                error="No text provided for analysis"
            )
        
        try:
            if analysis_type == "basic":
                result = self._basic_analysis(text)
            elif analysis_type == "detailed":
                result = self._detailed_analysis(text)
            elif analysis_type == "sentiment":
                result = self._sentiment_analysis(text)
            elif analysis_type == "keywords":
                result = self._keyword_extraction(text)
            elif analysis_type == "readability":
                result = self._readability_analysis(text)
            elif analysis_type == "entities":
                result = self._entity_extraction(text)
            else:
                result = {"error": f"Unknown analysis type: {analysis_type}"}
            
            return ToolResult(
                success=True,
                data=result,
                metadata={
                    "tool": self.name,
                    "analysis_type": analysis_type,
                    "text_length": len(text),
                    "language": language
                }
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                metadata={
                    "tool": self.name,
                    "analysis_type": analysis_type,
                    "text_length": len(text) if text else 0
                },
                error=f"Text analysis failed: {str(e)}"
            )
    
    def _basic_analysis(self, text: str) -> Dict[str, Any]:
        """Basic text statistics"""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        paragraphs = text.split('\n\n')
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return {
            "character_count": len(text),
            "character_count_no_spaces": len(text.replace(' ', '')),
            "word_count": len(words),
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs),
            "average_words_per_sentence": round(len(words) / len(sentences), 2) if sentences else 0,
            "average_characters_per_word": round(len(text.replace(' ', '')) / len(words), 2) if words else 0
        }
    
    def _detailed_analysis(self, text: str) -> Dict[str, Any]:
        """Detailed text analysis"""
        basic = self._basic_analysis(text)
        
        words = text.lower().split()
        word_freq = Counter(words)
        
        # Character analysis
        chars = [c for c in text if c.isalpha()]
        char_freq = Counter(chars)
        
        # Length analysis
        word_lengths = [len(word.strip('.,!?;:"()[]')) for word in words]
        sentence_lengths = [len(sentence.split()) for sentence in re.split(r'[.!?]+', text) if sentence.strip()]
        
        detailed = {
            **basic,
            "vocabulary_size": len(set(words)),
            "lexical_diversity": round(len(set(words)) / len(words), 4) if words else 0,
            "most_common_words": word_freq.most_common(10),
            "most_common_characters": char_freq.most_common(10),
            "word_length_stats": {
                "average": round(statistics.mean(word_lengths), 2) if word_lengths else 0,
                "median": round(statistics.median(word_lengths), 2) if word_lengths else 0,
                "min": min(word_lengths) if word_lengths else 0,
                "max": max(word_lengths) if word_lengths else 0
            },
            "sentence_length_stats": {
                "average": round(statistics.mean(sentence_lengths), 2) if sentence_lengths else 0,
                "median": round(statistics.median(sentence_lengths), 2) if sentence_lengths else 0,
                "min": min(sentence_lengths) if sentence_lengths else 0,
                "max": max(sentence_lengths) if sentence_lengths else 0
            }
        }
        
        return detailed
    
    def _sentiment_analysis(self, text: str) -> Dict[str, Any]:
        """Simple rule-based sentiment analysis"""
        # Simple positive and negative word lists
        positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'awesome',
            'love', 'like', 'enjoy', 'happy', 'pleased', 'satisfied', 'perfect', 'best',
            'beautiful', 'brilliant', 'outstanding', 'superb', 'magnificent'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'disgusting', 'hate', 'dislike',
            'angry', 'sad', 'disappointed', 'frustrated', 'annoyed', 'upset', 'worried',
            'worst', 'ugly', 'stupid', 'boring', 'useless', 'pathetic'
        }
        
        words = text.lower().split()
        positive_count = sum(1 for word in words if word.strip('.,!?;:"()[]') in positive_words)
        negative_count = sum(1 for word in words if word.strip('.,!?;:"()[]') in negative_words)
        
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            sentiment = "neutral"
            polarity = 0.0
        elif positive_count > negative_count:
            sentiment = "positive"
            polarity = (positive_count - negative_count) / len(words)
        elif negative_count > positive_count:
            sentiment = "negative"
            polarity = (negative_count - positive_count) / len(words) * -1
        else:
            sentiment = "neutral"
            polarity = 0.0
        
        return {
            "sentiment": sentiment,
            "polarity": round(polarity, 4),
            "positive_words": positive_count,
            "negative_words": negative_count,
            "neutral_words": len(words) - total_sentiment_words,
            "confidence": min(abs(polarity) * 5, 1.0)  # Simple confidence measure
        }
    
    def _keyword_extraction(self, text: str) -> Dict[str, Any]:
        """Extract keywords using simple frequency analysis"""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 'been', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
            'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that', 'these', 'those'
        }
        
        # Clean and filter words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())  # Words with 3+ letters
        keywords = [word for word in words if word not in stop_words]
        
        word_freq = Counter(keywords)
        
        # Extract phrases (simple bigrams)
        bigrams = []
        for i in range(len(keywords) - 1):
            bigram = f"{keywords[i]} {keywords[i+1]}"
            bigrams.append(bigram)
        
        bigram_freq = Counter(bigrams)
        
        return {
            "single_keywords": word_freq.most_common(15),
            "keyword_phrases": bigram_freq.most_common(10),
            "total_unique_keywords": len(word_freq),
            "keyword_density": round(len(keywords) / len(text.split()), 4)
        }
    
    def _readability_analysis(self, text: str) -> Dict[str, Any]:
        """Simple readability analysis"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = text.split()
        
        if not sentences or not words:
            return {"error": "Insufficient text for readability analysis"}
        
        # Count syllables (simplified)
        def count_syllables(word):
            word = word.lower().strip('.,!?;:"()[]')
            vowels = 'aeiouy'
            syllable_count = 0
            prev_was_vowel = False
            
            for char in word:
                if char in vowels:
                    if not prev_was_vowel:
                        syllable_count += 1
                    prev_was_vowel = True
                else:
                    prev_was_vowel = False
            
            # Handle silent e
            if word.endswith('e') and syllable_count > 1:
                syllable_count -= 1
            
            return max(1, syllable_count)  # At least 1 syllable
        
        total_syllables = sum(count_syllables(word) for word in words)
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = total_syllables / len(words)
        
        # Simplified Flesch Reading Ease Score
        flesch_score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        flesch_score = max(0, min(100, flesch_score))  # Clamp between 0-100
        
        # Reading level interpretation
        if flesch_score >= 90:
            reading_level = "Very Easy"
        elif flesch_score >= 80:
            reading_level = "Easy"
        elif flesch_score >= 70:
            reading_level = "Fairly Easy"
        elif flesch_score >= 60:
            reading_level = "Standard"
        elif flesch_score >= 50:
            reading_level = "Fairly Difficult"
        elif flesch_score >= 30:
            reading_level = "Difficult"
        else:
            reading_level = "Very Difficult"
        
        return {
            "flesch_reading_ease": round(flesch_score, 2),
            "reading_level": reading_level,
            "average_sentence_length": round(avg_sentence_length, 2),
            "average_syllables_per_word": round(avg_syllables_per_word, 2),
            "total_syllables": total_syllables,
            "complex_words": len([word for word in words if count_syllables(word) >= 3])
        }
    
    def _entity_extraction(self, text: str) -> Dict[str, Any]:
        """Simple named entity extraction using patterns"""
        entities = {
            "emails": [],
            "urls": [],
            "phone_numbers": [],
            "dates": [],
            "numbers": [],
            "capitalized_words": []
        }
        
        # Email pattern
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        entities["emails"] = re.findall(email_pattern, text)
        
        # URL pattern
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        entities["urls"] = re.findall(url_pattern, text)
        
        # Phone pattern (simple)
        phone_pattern = r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b'
        entities["phone_numbers"] = re.findall(phone_pattern, text)
        
        # Date pattern (simple)
        date_pattern = r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b'
        entities["dates"] = re.findall(date_pattern, text)
        
        # Numbers
        number_pattern = r'\b\d+(?:\.\d+)?\b'
        entities["numbers"] = re.findall(number_pattern, text)
        
        # Capitalized words (potential proper nouns)
        cap_words = re.findall(r'\b[A-Z][a-z]+\b', text)
        entities["capitalized_words"] = list(set(cap_words))  # Remove duplicates
        
        # Count entities
        entity_counts = {key: len(value) for key, value in entities.items()}
        
        return {
            "entities": entities,
            "entity_counts": entity_counts,
            "total_entities": sum(entity_counts.values())
        }
