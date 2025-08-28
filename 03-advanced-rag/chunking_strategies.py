"""
Advanced chunking strategies for RAG systems.

This module implements various sophisticated chunking techniques that go beyond
simple fixed-size splitting to improve retrieval quality and context preservation.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None


@dataclass
class Chunk:
    """Represents a document chunk with metadata."""
    content: str
    start_idx: int
    end_idx: int
    metadata: Dict[str, Any]
    chunk_id: str
    parent_id: Optional[str] = None
    level: int = 0


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    @abstractmethod
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text into chunks using the specific strategy."""
        pass
    
    def _generate_chunk_id(self, doc_id: str, chunk_idx: int) -> str:
        """Generate unique chunk identifier."""
        return f"{doc_id}_chunk_{chunk_idx}"


class FixedSizeChunker(BaseChunker):
    """Traditional fixed-size chunking with overlap."""
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text into fixed-size chunks with overlap."""
        if metadata is None:
            metadata = {}
        
        chunks = []
        doc_id = metadata.get('doc_id', 'unknown')
        
        # Split into sentences for better boundaries
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        current_chunk = ""
        start_idx = 0
        chunk_idx = 0
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                # Create chunk
                chunk = Chunk(
                    content=current_chunk.strip(),
                    start_idx=start_idx,
                    end_idx=start_idx + len(current_chunk),
                    metadata={**metadata, 'chunk_type': 'fixed_size'},
                    chunk_id=self._generate_chunk_id(doc_id, chunk_idx)
                )
                chunks.append(chunk)
                
                # Prepare next chunk with overlap
                overlap_text = current_chunk[-self.overlap:] if len(current_chunk) > self.overlap else current_chunk
                current_chunk = overlap_text + " " + sentence
                start_idx = start_idx + len(current_chunk) - len(overlap_text) - len(sentence) - 1
                chunk_idx += 1
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        # Add final chunk
        if current_chunk:
            chunk = Chunk(
                content=current_chunk.strip(),
                start_idx=start_idx,
                end_idx=start_idx + len(current_chunk),
                metadata={**metadata, 'chunk_type': 'fixed_size'},
                chunk_id=self._generate_chunk_id(doc_id, chunk_idx)
            )
            chunks.append(chunk)
        
        return chunks


class SemanticChunker(BaseChunker):
    """Semantic chunking based on sentence embeddings and similarity."""
    
    def __init__(self, chunk_size: int = 512, similarity_threshold: float = 0.7, model_name: str = 'all-MiniLM-L6-v2'):
        super().__init__(chunk_size)
        self.similarity_threshold = similarity_threshold
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
            print("Warning: SentenceTransformer not available. Semantic chunking will fall back to fixed-size chunking.")
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Split text based on semantic similarity between sentences."""
        if metadata is None:
            metadata = {}
        
        doc_id = metadata.get('doc_id', 'unknown')
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return [Chunk(
                content=text,
                start_idx=0,
                end_idx=len(text),
                metadata={**metadata, 'chunk_type': 'semantic'},
                chunk_id=self._generate_chunk_id(doc_id, 0)
            )]
        
        # Get sentence embeddings
        if not self.model:
            # Fall back to fixed-size chunking if no model available
            fixed_chunker = FixedSizeChunker(self.chunk_size, self.overlap)
            return fixed_chunker.chunk_text(text, metadata)
        
        embeddings = self.model.encode(sentences)
        
        # Find semantic boundaries
        boundaries = [0]  # Always start with first sentence
        
        for i in range(1, len(sentences)):
            # Calculate similarity with previous sentence
            if NUMPY_AVAILABLE:
                similarity = np.dot(embeddings[i-1], embeddings[i]) / (
                    np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
                )
            else:
                # Simple fallback similarity calculation
                similarity = sum(a * b for a, b in zip(embeddings[i-1], embeddings[i]))
                norm1 = sum(a * a for a in embeddings[i-1]) ** 0.5
                norm2 = sum(a * a for a in embeddings[i]) ** 0.5
                similarity = similarity / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0
            
            # If similarity is below threshold, create boundary
            if similarity < self.similarity_threshold:
                boundaries.append(i)
        
        boundaries.append(len(sentences))  # Always end with last sentence
        
        # Create chunks based on boundaries
        chunks = []
        start_char = 0
        
        for i in range(len(boundaries) - 1):
            start_sent = boundaries[i]
            end_sent = boundaries[i + 1]
            
            chunk_sentences = sentences[start_sent:end_sent]
            chunk_content = '. '.join(chunk_sentences)
            
            # Respect maximum chunk size
            if len(chunk_content) > self.chunk_size:
                # Fall back to fixed-size chunking for this segment
                fixed_chunker = FixedSizeChunker(self.chunk_size, self.overlap)
                sub_chunks = fixed_chunker.chunk_text(chunk_content, metadata)
                chunks.extend(sub_chunks)
            else:
                chunk = Chunk(
                    content=chunk_content,
                    start_idx=start_char,
                    end_idx=start_char + len(chunk_content),
                    metadata={**metadata, 'chunk_type': 'semantic'},
                    chunk_id=self._generate_chunk_id(doc_id, len(chunks))
                )
                chunks.append(chunk)
            
            start_char += len(chunk_content) + 2  # +2 for '. '
        
        return chunks


class SlidingWindowChunker(BaseChunker):
    """Sliding window chunking with configurable step size."""
    
    def __init__(self, chunk_size: int = 512, step_size: int = 256):
        super().__init__(chunk_size)
        self.step_size = step_size
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Create overlapping chunks using sliding window."""
        if metadata is None:
            metadata = {}
        
        doc_id = metadata.get('doc_id', 'unknown')
        chunks = []
        
        # Split into words for better control
        words = text.split()
        
        chunk_idx = 0
        start_word = 0
        
        while start_word < len(words):
            # Determine chunk boundaries
            end_word = min(start_word + self.chunk_size, len(words))
            
            # Extract chunk words
            chunk_words = words[start_word:end_word]
            chunk_content = ' '.join(chunk_words)
            
            # Calculate character positions (approximate)
            start_char = len(' '.join(words[:start_word]))
            end_char = start_char + len(chunk_content)
            
            chunk = Chunk(
                content=chunk_content,
                start_idx=start_char,
                end_idx=end_char,
                metadata={**metadata, 'chunk_type': 'sliding_window'},
                chunk_id=self._generate_chunk_id(doc_id, chunk_idx)
            )
            chunks.append(chunk)
            
            # Move window
            start_word += self.step_size
            chunk_idx += 1
            
            # Break if we've reached the end
            if end_word >= len(words):
                break
        
        return chunks


class HierarchicalChunker(BaseChunker):
    """Hierarchical chunking that creates parent-child relationships."""
    
    def __init__(self, 
                 parent_chunk_size: int = 2048,
                 child_chunk_size: int = 512,
                 overlap: int = 50):
        super().__init__(child_chunk_size, overlap)
        self.parent_chunk_size = parent_chunk_size
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Create hierarchical chunks with parent-child relationships."""
        if metadata is None:
            metadata = {}
        
        doc_id = metadata.get('doc_id', 'unknown')
        all_chunks = []
        
        # First, create parent chunks
        parent_chunker = FixedSizeChunker(self.parent_chunk_size, self.overlap)
        parent_chunks = parent_chunker.chunk_text(text, {**metadata, 'level': 'parent'})
        
        # Then create child chunks for each parent
        for parent_idx, parent_chunk in enumerate(parent_chunks):
            # Update parent metadata
            parent_chunk.metadata['chunk_type'] = 'hierarchical_parent'
            parent_chunk.level = 0
            all_chunks.append(parent_chunk)
            
            # Create child chunks
            child_chunker = FixedSizeChunker(self.chunk_size, self.overlap)
            child_chunks = child_chunker.chunk_text(
                parent_chunk.content, 
                {**metadata, 'level': 'child'}
            )
            
            for child_idx, child_chunk in enumerate(child_chunks):
                child_chunk.metadata['chunk_type'] = 'hierarchical_child'
                child_chunk.parent_id = parent_chunk.chunk_id
                child_chunk.level = 1
                child_chunk.chunk_id = f"{parent_chunk.chunk_id}_child_{child_idx}"
                all_chunks.append(child_chunk)
        
        return all_chunks


class StructureAwareChunker(BaseChunker):
    """Document structure-aware chunking (headers, paragraphs, etc.)."""
    
    def __init__(self, chunk_size: int = 512, respect_structure: bool = True):
        super().__init__(chunk_size)
        self.respect_structure = respect_structure
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Chunk]:
        """Chunk text while respecting document structure."""
        if metadata is None:
            metadata = {}
        
        doc_id = metadata.get('doc_id', 'unknown')
        chunks = []
        
        # Detect document structure
        sections = self._detect_sections(text)
        
        chunk_idx = 0
        for section in sections:
            section_chunks = self._chunk_section(
                section, doc_id, chunk_idx, metadata
            )
            chunks.extend(section_chunks)
            chunk_idx += len(section_chunks)
        
        return chunks
    
    def _detect_sections(self, text: str) -> List[Dict[str, Any]]:
        """Detect document sections (headers, paragraphs, lists)."""
        sections = []
        lines = text.split('\n')
        
        current_section = {
            'type': 'paragraph',
            'content': '',
            'level': 0,
            'start_line': 0
        }
        
        for line_idx, line in enumerate(lines):
            line = line.strip()
            
            if not line:  # Empty line - section boundary
                if current_section['content']:
                    sections.append(current_section)
                    current_section = {
                        'type': 'paragraph',
                        'content': '',
                        'level': 0,
                        'start_line': line_idx + 1
                    }
                continue
            
            # Detect headers (simple heuristic)
            if self._is_header(line):
                if current_section['content']:
                    sections.append(current_section)
                
                current_section = {
                    'type': 'header',
                    'content': line,
                    'level': self._get_header_level(line),
                    'start_line': line_idx
                }
                sections.append(current_section)
                
                current_section = {
                    'type': 'paragraph',
                    'content': '',
                    'level': 0,
                    'start_line': line_idx + 1
                }
            else:
                current_section['content'] += line + ' '
        
        # Add final section
        if current_section['content']:
            sections.append(current_section)
        
        return sections
    
    def _is_header(self, line: str) -> bool:
        """Simple heuristic to detect headers."""
        # Check for markdown headers
        if line.startswith('#'):
            return True
        
        # Check for all caps (potential header)
        if len(line) < 100 and line.isupper() and len(line.split()) <= 10:
            return True
        
        # Check for title case with no punctuation at end
        words = line.split()
        if (len(words) <= 10 and 
            all(word[0].isupper() for word in words if word) and
            not line.endswith(('.', '!', '?'))):
            return True
        
        return False
    
    def _get_header_level(self, line: str) -> int:
        """Determine header level."""
        if line.startswith('#'):
            return len(line) - len(line.lstrip('#'))
        return 1
    
    def _chunk_section(self, section: Dict[str, Any], doc_id: str, 
                      start_chunk_idx: int, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk a single section."""
        content = section['content'].strip()
        if not content:
            return []
        
        # For headers, create single chunk
        if section['type'] == 'header':
            return [Chunk(
                content=content,
                start_idx=0,  # Would need more sophisticated tracking
                end_idx=len(content),
                metadata={
                    **metadata, 
                    'chunk_type': 'structure_aware',
                    'section_type': 'header',
                    'header_level': section['level']
                },
                chunk_id=self._generate_chunk_id(doc_id, start_chunk_idx)
            )]
        
        # For content, use fixed-size chunking if needed
        if len(content) <= self.chunk_size:
            return [Chunk(
                content=content,
                start_idx=0,
                end_idx=len(content),
                metadata={
                    **metadata,
                    'chunk_type': 'structure_aware',
                    'section_type': section['type']
                },
                chunk_id=self._generate_chunk_id(doc_id, start_chunk_idx)
            )]
        else:
            # Split large sections
            fixed_chunker = FixedSizeChunker(self.chunk_size, self.overlap)
            sub_chunks = fixed_chunker.chunk_text(content, metadata)
            
            # Update metadata for structure awareness
            for i, chunk in enumerate(sub_chunks):
                chunk.metadata.update({
                    'chunk_type': 'structure_aware',
                    'section_type': section['type']
                })
                chunk.chunk_id = self._generate_chunk_id(doc_id, start_chunk_idx + i)
            
            return sub_chunks


class ChunkingEvaluator:
    """Evaluate and compare different chunking strategies."""
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_chunking(self, chunker: BaseChunker, text: str, 
                         metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Evaluate a chunking strategy on given text."""
        chunks = chunker.chunk_text(text, metadata)
        
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        
        if NUMPY_AVAILABLE and chunk_sizes:
            avg_size = np.mean(chunk_sizes)
            std_size = np.std(chunk_sizes)
        elif chunk_sizes:
            avg_size = sum(chunk_sizes) / len(chunk_sizes)
            mean_size = avg_size
            variance = sum((x - mean_size) ** 2 for x in chunk_sizes) / len(chunk_sizes)
            std_size = variance ** 0.5
        else:
            avg_size = std_size = 0
        
        metrics = {
            'num_chunks': len(chunks),
            'avg_chunk_size': avg_size,
            'std_chunk_size': std_size,
            'min_chunk_size': min(chunk_sizes) if chunk_sizes else 0,
            'max_chunk_size': max(chunk_sizes) if chunk_sizes else 0,
            'total_characters': sum(chunk_sizes),
            'compression_ratio': sum(chunk_sizes) / len(text) if text else 0
        }
        
        return metrics
    
    def compare_strategies(self, text: str, strategies: List[Tuple[str, BaseChunker]], 
                          metadata: Dict[str, Any] = None) -> Dict[str, Dict[str, Any]]:
        """Compare multiple chunking strategies."""
        results = {}
        
        for name, chunker in strategies:
            results[name] = self.evaluate_chunking(chunker, text, metadata)
        
        return results


# Example usage and testing
if __name__ == "__main__":
    # Sample text for testing
    sample_text = """
    Artificial Intelligence and Machine Learning Overview
    
    Artificial intelligence (AI) is a broad field of computer science concerned with building smart machines capable of performing tasks that typically require human intelligence. Machine learning is a subset of AI that focuses on the development of algorithms that can learn and make decisions from data.
    
    Deep Learning Fundamentals
    
    Deep learning is a subset of machine learning that uses neural networks with multiple layers. These networks can automatically learn representations from data such as images, text, or audio. The key advantage of deep learning is its ability to automatically extract features from raw data.
    
    Natural Language Processing
    
    Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret and manipulate human language. NLP draws from many disciplines, including computer science and computational linguistics, in its pursuit to fill the gap between human communication and computer understanding.
    """
    
    # Test different chunking strategies
    strategies = [
        ("Fixed Size", FixedSizeChunker(chunk_size=200, overlap=50)),
        ("Semantic", SemanticChunker(chunk_size=300, similarity_threshold=0.6)),
        ("Sliding Window", SlidingWindowChunker(chunk_size=150, step_size=100)),
        ("Hierarchical", HierarchicalChunker(parent_chunk_size=500, child_chunk_size=200)),
        ("Structure Aware", StructureAwareChunker(chunk_size=250))
    ]
    
    evaluator = ChunkingEvaluator()
    results = evaluator.compare_strategies(
        sample_text, 
        strategies, 
        metadata={'doc_id': 'test_doc'}
    )
    
    print("Chunking Strategy Comparison:")
    print("=" * 50)
    
    for strategy_name, metrics in results.items():
        print(f"\n{strategy_name}:")
        print(f"  Number of chunks: {metrics['num_chunks']}")
        print(f"  Average chunk size: {metrics['avg_chunk_size']:.1f}")
        print(f"  Size std deviation: {metrics['std_chunk_size']:.1f}")
        print(f"  Size range: {metrics['min_chunk_size']} - {metrics['max_chunk_size']}")
        print(f"  Compression ratio: {metrics['compression_ratio']:.3f}")
