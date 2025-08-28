"""
Document processing utilities for RAG implementation
"""

import os
import re
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import hashlib

try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import requests
    from bs4 import BeautifulSoup
    WEB_AVAILABLE = True
except ImportError:
    WEB_AVAILABLE = False

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False


class DocumentChunker:
    """
    Handles document chunking with various strategies
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, 
                 separator: str = "\n\n", length_function: str = "len"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        self.length_function = length_function
        
        # Initialize tokenizer if available
        self.tokenizer = None
        if TIKTOKEN_AVAILABLE and length_function == "tiktoken":
            try:
                self.tokenizer = tiktoken.get_encoding("cl100k_base")
            except Exception:
                print("⚠️  Warning: Could not initialize tiktoken, falling back to character count")
                self.length_function = "len"
    
    def _get_length(self, text: str) -> int:
        """Get length of text based on configured function"""
        if self.length_function == "tiktoken" and self.tokenizer:
            return len(self.tokenizer.encode(text))
        return len(text)
    
    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text.strip():
            return []
        
        # Split by separator first
        splits = text.split(self.separator)
        
        chunks = []
        current_chunk = ""
        
        for split in splits:
            split = split.strip()
            if not split:
                continue
            
            # Check if adding this split would exceed chunk size
            potential_chunk = current_chunk + (self.separator if current_chunk else "") + split
            
            if self._get_length(potential_chunk) <= self.chunk_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk if it exists
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, metadata, len(chunks)))
                
                # Handle case where single split is larger than chunk_size
                if self._get_length(split) > self.chunk_size:
                    # Split the large text into smaller pieces
                    sub_chunks = self._split_large_text(split, metadata, len(chunks))
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = split
        
        # Add final chunk
        if current_chunk:
            chunks.append(self._create_chunk(current_chunk, metadata, len(chunks)))
        
        # Add overlap between chunks
        if self.chunk_overlap > 0:
            chunks = self._add_overlap(chunks)
        
        return chunks
    
    def _create_chunk(self, text: str, metadata: Optional[Dict[str, Any]], chunk_id: int) -> Dict[str, Any]:
        """Create a chunk dictionary with metadata"""
        chunk_metadata = metadata.copy() if metadata else {}
        chunk_metadata.update({
            "chunk_id": chunk_id,
            "chunk_size": self._get_length(text),
            "chunk_hash": hashlib.md5(text.encode()).hexdigest()[:8]
        })
        
        return {
            "text": text.strip(),
            "metadata": chunk_metadata
        }
    
    def _split_large_text(self, text: str, metadata: Optional[Dict[str, Any]], start_id: int) -> List[Dict[str, Any]]:
        """Split text that's larger than chunk_size"""
        chunks = []
        words = text.split()
        current_chunk = ""
        chunk_id = start_id
        
        for word in words:
            potential_chunk = current_chunk + (" " if current_chunk else "") + word
            
            if self._get_length(potential_chunk) <= self.chunk_size:
                current_chunk = potential_chunk
            else:
                if current_chunk:
                    chunks.append(self._create_chunk(current_chunk, metadata, chunk_id))
                    chunk_id += 1
                current_chunk = word
        
        if current_chunk:
            chunks.append(self._create_chunk(current_chunk, metadata, chunk_id))
        
        return chunks
    
    def _add_overlap(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add overlap between consecutive chunks"""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = [chunks[0]]  # First chunk remains unchanged
        
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i-1]["text"]
            current_chunk = chunks[i]["text"]
            
            # Get overlap from previous chunk
            prev_words = prev_chunk.split()
            overlap_words = prev_words[-self.chunk_overlap:] if len(prev_words) >= self.chunk_overlap else prev_words
            overlap_text = " ".join(overlap_words)
            
            # Combine overlap with current chunk
            new_text = overlap_text + " " + current_chunk
            
            # Update chunk
            updated_chunk = chunks[i].copy()
            updated_chunk["text"] = new_text
            updated_chunk["metadata"]["chunk_size"] = self._get_length(new_text)
            updated_chunk["metadata"]["has_overlap"] = True
            
            overlapped_chunks.append(updated_chunk)
        
        return overlapped_chunks


class DocumentLoader:
    """
    Loads documents from various sources and formats
    """
    
    def __init__(self):
        self.supported_extensions = {".txt", ".md", ".py", ".js", ".html", ".css", ".json"}
        if PDF_AVAILABLE:
            self.supported_extensions.add(".pdf")
        if DOCX_AVAILABLE:
            self.supported_extensions.add(".docx")
    
    def load_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load a single file and return document with metadata
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with text content and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {extension}")
        
        # Extract metadata
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "extension": extension,
            "size": file_path.stat().st_size,
            "modified": file_path.stat().st_mtime,
        }
        
        # Load content based on file type
        if extension == ".pdf":
            content = self._load_pdf(file_path)
        elif extension == ".docx":
            content = self._load_docx(file_path)
        else:
            content = self._load_text_file(file_path)
        
        return {
            "text": content,
            "metadata": metadata
        }
    
    def load_directory(self, directory_path: Union[str, Path], 
                      recursive: bool = True, 
                      file_pattern: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load all supported files from a directory
        
        Args:
            directory_path: Path to directory
            recursive: Whether to search subdirectories
            file_pattern: Optional regex pattern to filter files
            
        Returns:
            List of document dictionaries
        """
        directory_path = Path(directory_path)
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        documents = []
        pattern = re.compile(file_pattern) if file_pattern else None
        
        # Get files
        if recursive:
            files = directory_path.rglob("*")
        else:
            files = directory_path.glob("*")
        
        for file_path in files:
            if not file_path.is_file():
                continue
            
            # Check extension
            if file_path.suffix.lower() not in self.supported_extensions:
                continue
            
            # Check pattern
            if pattern and not pattern.search(file_path.name):
                continue
            
            try:
                document = self.load_file(file_path)
                documents.append(document)
                print(f"✅ Loaded: {file_path.name}")
            except Exception as e:
                print(f"❌ Failed to load {file_path.name}: {e}")
        
        return documents
    
    def load_url(self, url: str) -> Dict[str, Any]:
        """
        Load content from a URL
        
        Args:
            url: URL to load
            
        Returns:
            Dictionary with text content and metadata
        """
        if not WEB_AVAILABLE:
            raise ImportError("requests and beautifulsoup4 required for URL loading")
        
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text content
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            metadata = {
                "source": url,
                "title": soup.title.string if soup.title else "Unknown",
                "content_type": response.headers.get("content-type", "unknown"),
                "status_code": response.status_code,
            }
            
            return {
                "text": text,
                "metadata": metadata
            }
            
        except Exception as e:
            raise Exception(f"Failed to load URL {url}: {e}")
    
    def _load_text_file(self, file_path: Path) -> str:
        """Load plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load PDF file"""
        if not PDF_AVAILABLE:
            raise ImportError("PyPDF2 required for PDF loading")
        
        text = ""
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    
    def _load_docx(self, file_path: Path) -> str:
        """Load DOCX file"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx required for DOCX loading")
        
        doc = DocxDocument(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text


class DocumentProcessor:
    """
    Main document processor that combines loading and chunking
    """
    
    def __init__(self, chunker: DocumentChunker, loader: DocumentLoader):
        self.chunker = chunker
        self.loader = loader
    
    def process_file(self, file_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Process a single file into chunks"""
        document = self.loader.load_file(file_path)
        return self.chunker.chunk_text(document["text"], document["metadata"])
    
    def process_directory(self, directory_path: Union[str, Path], **kwargs) -> List[Dict[str, Any]]:
        """Process all files in a directory into chunks"""
        documents = self.loader.load_directory(directory_path, **kwargs)
        
        all_chunks = []
        for document in documents:
            chunks = self.chunker.chunk_text(document["text"], document["metadata"])
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def process_url(self, url: str) -> List[Dict[str, Any]]:
        """Process a URL into chunks"""
        document = self.loader.load_url(url)
        return self.chunker.chunk_text(document["text"], document["metadata"])
    
    def process_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Process raw text into chunks"""
        return self.chunker.chunk_text(text, metadata)


def create_processor(chunk_size: int = 500, chunk_overlap: int = 50) -> DocumentProcessor:
    """Create a document processor with default settings"""
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    loader = DocumentLoader()
    return DocumentProcessor(chunker, loader)


if __name__ == "__main__":
    # Demo the document processor
    print("🔄 Document Processor Demo\n")
    
    # Create processor
    processor = create_processor(chunk_size=200, chunk_overlap=20)
    
    # Demo text processing
    sample_text = """
    Artificial Intelligence (AI) has become one of the most transformative technologies of our time. 
    Machine learning algorithms can analyze vast datasets to identify patterns and make predictions 
    that were previously impossible for humans to detect.
    
    Deep learning, a subset of machine learning, uses neural networks with multiple layers to solve 
    complex problems. These networks can learn hierarchical representations of data, making them 
    particularly effective for tasks like image recognition and natural language processing.
    
    Natural Language Processing (NLP) enables computers to understand, interpret, and generate human 
    language in a valuable way. Modern NLP systems can translate languages, summarize documents, 
    and even engage in conversations that feel natural to humans.
    """
    
    chunks = processor.process_text(sample_text, {"source": "demo", "topic": "AI"})
    
    print(f"📊 Created {len(chunks)} chunks from sample text:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\nChunk {i}:")
        print(f"  Text: {chunk['text'][:100]}...")
        print(f"  Size: {chunk['metadata']['chunk_size']}")
        print(f"  Hash: {chunk['metadata']['chunk_hash']}")
    
    print(f"\n✅ Document processing demo complete!")
    print(f"💡 Try processing your own files with: processor.process_file('path/to/file.txt')")
