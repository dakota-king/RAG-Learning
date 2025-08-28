# RAG Fundamentals

## What is Retrieval-Augmented Generation (RAG)?

RAG is a technique that combines the power of large language models with external knowledge retrieval. Instead of relying solely on the model's training data, RAG systems can access and incorporate relevant information from external sources in real-time.

## Why RAG?

### Problems RAG Solves:
1. **Knowledge Cutoff**: LLMs have training data cutoffs
2. **Hallucination**: Models can generate false information
3. **Domain-Specific Knowledge**: Need access to private/specialized data
4. **Cost**: Fine-tuning large models is expensive
5. **Freshness**: Need up-to-date information

### RAG Benefits:
- ✅ Access to current information
- ✅ Reduced hallucinations
- ✅ Cost-effective knowledge updates
- ✅ Transparent source attribution
- ✅ Domain-specific expertise

## Core RAG Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│   Query     │────│   Retrieval  │────│   Context   │
│             │    │   System     │    │   + Query   │
└─────────────┘    └──────────────┘    └─────────────┘
                           │                    │
                           │                    ▼
                   ┌──────────────┐    ┌─────────────┐
                   │   Vector     │    │     LLM     │
                   │  Database    │    │  Generator  │
                   └──────────────┘    └─────────────┘
                           ▲                    │
                           │                    ▼
                   ┌──────────────┐    ┌─────────────┐
                   │  Documents   │    │  Response   │
                   │ (Embeddings) │    │             │
                   └──────────────┘    └─────────────┘
```

## Key Components

### 1. Document Processing
- **Chunking**: Break documents into manageable pieces
- **Embedding**: Convert text to vector representations
- **Storage**: Store embeddings in vector database

### 2. Retrieval System
- **Query Processing**: Convert user query to embeddings
- **Similarity Search**: Find relevant document chunks
- **Ranking**: Order results by relevance

### 3. Generation
- **Context Assembly**: Combine query with retrieved context
- **Prompt Engineering**: Structure input for LLM
- **Response Generation**: Generate final answer

## Types of RAG

### 1. Naive RAG
- Simple retrieve → generate pipeline
- Basic similarity search
- Minimal preprocessing

### 2. Advanced RAG
- Query preprocessing and routing
- Multiple retrieval strategies
- Result reranking and fusion

### 3. Modular RAG
- Flexible component architecture
- Specialized modules for different tasks
- Easy to customize and extend

## Vector Embeddings

Embeddings are numerical representations of text that capture semantic meaning:

```python
# Example: Similar texts have similar embeddings
"The cat sat on the mat" → [0.1, 0.8, 0.3, ...]
"A feline rested on the rug" → [0.2, 0.7, 0.4, ...]
```

### Popular Embedding Models:
- **OpenAI**: text-embedding-ada-002
- **Sentence Transformers**: all-MiniLM-L6-v2
- **Cohere**: embed-english-v3.0
- **Google**: text-embedding-gecko

## Vector Databases

Specialized databases for storing and querying high-dimensional vectors:

### Popular Options:
- **Chroma**: Open-source, easy to use
- **Pinecone**: Managed service, scalable
- **Weaviate**: GraphQL interface, hybrid search
- **FAISS**: Facebook's similarity search library

## Evaluation Metrics

### Retrieval Metrics:
- **Precision@K**: Relevant docs in top K results
- **Recall@K**: Fraction of relevant docs retrieved
- **MRR**: Mean Reciprocal Rank

### Generation Metrics:
- **Faithfulness**: Answer grounded in context
- **Answer Relevancy**: Response addresses query
- **Context Precision**: Retrieved context quality

## Next Steps

1. **Hands-on Practice**: Build your first RAG system
2. **Experiment**: Try different embedding models
3. **Optimize**: Improve chunking and retrieval strategies
4. **Scale**: Learn advanced techniques and deployment

Ready to build your first RAG system? Head to `02-implementation/`!
