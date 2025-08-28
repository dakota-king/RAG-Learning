"""
Advanced evaluation metrics for RAG systems.

This module implements comprehensive evaluation metrics for assessing
the quality of retrieval and generation in RAG systems.
"""

import re
import math
from typing import List, Dict, Any, Optional, Tuple, Set, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
import statistics

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None
    np = None

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    metric_name: str
    score: float
    details: Dict[str, Any]
    explanation: str


@dataclass
class RAGEvaluationSuite:
    """Complete evaluation suite results."""
    retrieval_metrics: Dict[str, EvaluationResult]
    generation_metrics: Dict[str, EvaluationResult]
    end_to_end_metrics: Dict[str, EvaluationResult]
    overall_score: float
    summary: Dict[str, Any]


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics."""
    
    @abstractmethod
    def evaluate(self, **kwargs) -> EvaluationResult:
        """Evaluate and return metric result."""
        pass


class RetrievalMetrics:
    """Metrics for evaluating retrieval quality."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
    
    def precision_at_k(self, retrieved_docs: List[str], relevant_docs: List[str], k: int) -> EvaluationResult:
        """Calculate Precision@K."""
        if not retrieved_docs or k <= 0:
            return EvaluationResult(
                metric_name=f"Precision@{k}",
                score=0.0,
                details={"retrieved": 0, "relevant_retrieved": 0},
                explanation="No documents retrieved or k <= 0"
            )
        
        top_k = retrieved_docs[:k]
        relevant_retrieved = len([doc for doc in top_k if doc in relevant_docs])
        precision = relevant_retrieved / len(top_k)
        
        return EvaluationResult(
            metric_name=f"Precision@{k}",
            score=precision,
            details={
                "k": k,
                "retrieved": len(top_k),
                "relevant_retrieved": relevant_retrieved,
                "total_relevant": len(relevant_docs)
            },
            explanation=f"Precision@{k}: {relevant_retrieved}/{len(top_k)} = {precision:.3f}"
        )
    
    def recall_at_k(self, retrieved_docs: List[str], relevant_docs: List[str], k: int) -> EvaluationResult:
        """Calculate Recall@K."""
        if not relevant_docs:
            return EvaluationResult(
                metric_name=f"Recall@{k}",
                score=0.0,
                details={"retrieved": 0, "relevant_retrieved": 0, "total_relevant": 0},
                explanation="No relevant documents provided"
            )
        
        top_k = retrieved_docs[:k] if retrieved_docs else []
        relevant_retrieved = len([doc for doc in top_k if doc in relevant_docs])
        recall = relevant_retrieved / len(relevant_docs)
        
        return EvaluationResult(
            metric_name=f"Recall@{k}",
            score=recall,
            details={
                "k": k,
                "retrieved": len(top_k),
                "relevant_retrieved": relevant_retrieved,
                "total_relevant": len(relevant_docs)
            },
            explanation=f"Recall@{k}: {relevant_retrieved}/{len(relevant_docs)} = {recall:.3f}"
        )
    
    def mean_reciprocal_rank(self, retrieved_docs: List[str], relevant_docs: List[str]) -> EvaluationResult:
        """Calculate Mean Reciprocal Rank (MRR)."""
        if not retrieved_docs or not relevant_docs:
            return EvaluationResult(
                metric_name="MRR",
                score=0.0,
                details={"first_relevant_rank": None},
                explanation="No documents retrieved or no relevant documents"
            )
        
        for i, doc in enumerate(retrieved_docs, 1):
            if doc in relevant_docs:
                mrr = 1.0 / i
                return EvaluationResult(
                    metric_name="MRR",
                    score=mrr,
                    details={"first_relevant_rank": i},
                    explanation=f"MRR: First relevant document at rank {i}, score = 1/{i} = {mrr:.3f}"
                )
        
        return EvaluationResult(
            metric_name="MRR",
            score=0.0,
            details={"first_relevant_rank": None},
            explanation="No relevant documents found in retrieved results"
        )
    
    def normalized_dcg(self, retrieved_docs: List[str], relevance_scores: Dict[str, float], k: int) -> EvaluationResult:
        """Calculate Normalized Discounted Cumulative Gain (NDCG@K)."""
        if not retrieved_docs or not relevance_scores:
            return EvaluationResult(
                metric_name=f"NDCG@{k}",
                score=0.0,
                details={"dcg": 0.0, "idcg": 0.0},
                explanation="No documents or relevance scores provided"
            )
        
        # Calculate DCG
        dcg = 0.0
        for i, doc in enumerate(retrieved_docs[:k]):
            relevance = relevance_scores.get(doc, 0.0)
            if i == 0:
                dcg += relevance
            else:
                dcg += relevance / math.log2(i + 1)
        
        # Calculate IDCG (Ideal DCG)
        ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg = 0.0
        for i, score in enumerate(ideal_scores):
            if i == 0:
                idcg += score
            else:
                idcg += score / math.log2(i + 1)
        
        ndcg = dcg / idcg if idcg > 0 else 0.0
        
        return EvaluationResult(
            metric_name=f"NDCG@{k}",
            score=ndcg,
            details={"dcg": dcg, "idcg": idcg, "k": k},
            explanation=f"NDCG@{k}: DCG({dcg:.3f}) / IDCG({idcg:.3f}) = {ndcg:.3f}"
        )
    
    def context_relevance(self, query: str, retrieved_contexts: List[str]) -> EvaluationResult:
        """Evaluate relevance of retrieved contexts to query."""
        if not self.model or not retrieved_contexts:
            return EvaluationResult(
                metric_name="Context_Relevance",
                score=0.0,
                details={"num_contexts": len(retrieved_contexts)},
                explanation="No model available or no contexts provided"
            )
        
        # Encode query and contexts
        query_embedding = self.model.encode([query])[0]
        context_embeddings = self.model.encode(retrieved_contexts)
        
        # Calculate similarities
        similarities = []
        for context_emb in context_embeddings:
            similarity = np.dot(query_embedding, context_emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(context_emb)
            )
            similarities.append(float(similarity))
        
        avg_relevance = statistics.mean(similarities) if similarities else 0.0
        
        return EvaluationResult(
            metric_name="Context_Relevance",
            score=avg_relevance,
            details={
                "num_contexts": len(retrieved_contexts),
                "similarities": similarities,
                "min_similarity": min(similarities) if similarities else 0,
                "max_similarity": max(similarities) if similarities else 0
            },
            explanation=f"Average semantic similarity between query and {len(retrieved_contexts)} contexts: {avg_relevance:.3f}"
        )


class GenerationMetrics:
    """Metrics for evaluating generation quality."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            self.model = SentenceTransformer(model_name)
        else:
            self.model = None
        
        if NLTK_AVAILABLE:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
    
    def faithfulness(self, generated_answer: str, source_contexts: List[str]) -> EvaluationResult:
        """Evaluate faithfulness of generated answer to source contexts."""
        if not generated_answer or not source_contexts:
            return EvaluationResult(
                metric_name="Faithfulness",
                score=0.0,
                details={"supported_claims": 0, "total_claims": 0},
                explanation="No answer or contexts provided"
            )
        
        # Extract claims from generated answer (simple sentence-based approach)
        if NLTK_AVAILABLE:
            claims = sent_tokenize(generated_answer)
        else:
            claims = re.split(r'[.!?]+', generated_answer)
            claims = [claim.strip() for claim in claims if claim.strip()]
        
        # Check each claim against contexts
        supported_claims = 0
        claim_details = []
        
        for claim in claims:
            if len(claim.split()) < 3:  # Skip very short claims
                continue
            
            is_supported = self._is_claim_supported(claim, source_contexts)
            if is_supported:
                supported_claims += 1
            
            claim_details.append({
                "claim": claim,
                "supported": is_supported
            })
        
        faithfulness_score = supported_claims / len(claims) if claims else 0.0
        
        return EvaluationResult(
            metric_name="Faithfulness",
            score=faithfulness_score,
            details={
                "supported_claims": supported_claims,
                "total_claims": len(claims),
                "claim_details": claim_details
            },
            explanation=f"Faithfulness: {supported_claims}/{len(claims)} claims supported = {faithfulness_score:.3f}"
        )
    
    def answer_relevance(self, question: str, generated_answer: str) -> EvaluationResult:
        """Evaluate relevance of generated answer to the question."""
        if not self.model:
            return EvaluationResult(
                metric_name="Answer_Relevance",
                score=0.0,
                details={},
                explanation="No model available for semantic similarity"
            )
        
        if not question or not generated_answer:
            return EvaluationResult(
                metric_name="Answer_Relevance",
                score=0.0,
                details={},
                explanation="No question or answer provided"
            )
        
        # Calculate semantic similarity
        question_emb = self.model.encode([question])[0]
        answer_emb = self.model.encode([generated_answer])[0]
        
        similarity = np.dot(question_emb, answer_emb) / (
            np.linalg.norm(question_emb) * np.linalg.norm(answer_emb)
        )
        
        relevance_score = float(similarity)
        
        return EvaluationResult(
            metric_name="Answer_Relevance",
            score=relevance_score,
            details={"semantic_similarity": relevance_score},
            explanation=f"Semantic similarity between question and answer: {relevance_score:.3f}"
        )
    
    def context_precision(self, question: str, retrieved_contexts: List[str], 
                         generated_answer: str) -> EvaluationResult:
        """Evaluate precision of retrieved contexts for answering the question."""
        if not retrieved_contexts:
            return EvaluationResult(
                metric_name="Context_Precision",
                score=0.0,
                details={"useful_contexts": 0, "total_contexts": 0},
                explanation="No contexts provided"
            )
        
        # Determine which contexts are useful for the answer
        useful_contexts = 0
        context_details = []
        
        for i, context in enumerate(retrieved_contexts):
            is_useful = self._is_context_useful(question, context, generated_answer)
            if is_useful:
                useful_contexts += 1
            
            context_details.append({
                "context_index": i,
                "useful": is_useful,
                "context_preview": context[:100] + "..." if len(context) > 100 else context
            })
        
        precision_score = useful_contexts / len(retrieved_contexts)
        
        return EvaluationResult(
            metric_name="Context_Precision",
            score=precision_score,
            details={
                "useful_contexts": useful_contexts,
                "total_contexts": len(retrieved_contexts),
                "context_details": context_details
            },
            explanation=f"Context Precision: {useful_contexts}/{len(retrieved_contexts)} contexts useful = {precision_score:.3f}"
        )
    
    def bleu_score(self, generated_answer: str, reference_answers: List[str]) -> EvaluationResult:
        """Calculate BLEU score against reference answers."""
        if not NLTK_AVAILABLE or not reference_answers or not generated_answer:
            return EvaluationResult(
                metric_name="BLEU",
                score=0.0,
                details={},
                explanation="NLTK not available or no reference answers provided"
            )
        
        # Tokenize
        generated_tokens = word_tokenize(generated_answer.lower())
        reference_tokens_list = [word_tokenize(ref.lower()) for ref in reference_answers]
        
        # Calculate BLEU with smoothing
        smoothing = SmoothingFunction()
        bleu = sentence_bleu(
            reference_tokens_list, 
            generated_tokens,
            smoothing_function=smoothing.method1
        )
        
        return EvaluationResult(
            metric_name="BLEU",
            score=bleu,
            details={
                "num_references": len(reference_answers),
                "generated_length": len(generated_tokens),
                "reference_lengths": [len(ref) for ref in reference_tokens_list]
            },
            explanation=f"BLEU score against {len(reference_answers)} reference(s): {bleu:.3f}"
        )
    
    def _is_claim_supported(self, claim: str, contexts: List[str]) -> bool:
        """Check if a claim is supported by the contexts."""
        claim_words = set(claim.lower().split()) - self.stop_words
        
        for context in contexts:
            context_words = set(context.lower().split()) - self.stop_words
            overlap = len(claim_words.intersection(context_words))
            
            # Simple heuristic: if significant word overlap, consider supported
            if len(claim_words) > 0 and overlap / len(claim_words) > 0.5:
                return True
        
        return False
    
    def _is_context_useful(self, question: str, context: str, answer: str) -> bool:
        """Determine if a context is useful for answering the question."""
        # Simple heuristic: context is useful if it shares significant words with both question and answer
        question_words = set(question.lower().split()) - self.stop_words
        answer_words = set(answer.lower().split()) - self.stop_words
        context_words = set(context.lower().split()) - self.stop_words
        
        if not context_words:
            return False
        
        # Check overlap with question
        question_overlap = len(question_words.intersection(context_words)) / len(question_words) if question_words else 0
        
        # Check overlap with answer
        answer_overlap = len(answer_words.intersection(context_words)) / len(answer_words) if answer_words else 0
        
        # Context is useful if it has good overlap with both question and answer
        return question_overlap > 0.2 and answer_overlap > 0.2


class EndToEndMetrics:
    """End-to-end evaluation metrics for RAG systems."""
    
    def __init__(self):
        self.retrieval_metrics = RetrievalMetrics()
        self.generation_metrics = GenerationMetrics()
    
    def rag_pipeline_score(self, question: str, retrieved_contexts: List[str], 
                          generated_answer: str, relevant_docs: List[str] = None,
                          reference_answers: List[str] = None) -> EvaluationResult:
        """Calculate overall RAG pipeline score."""
        scores = []
        details = {}
        
        # Context relevance
        context_rel = self.retrieval_metrics.context_relevance(question, retrieved_contexts)
        scores.append(context_rel.score)
        details['context_relevance'] = context_rel.score
        
        # Answer relevance
        answer_rel = self.generation_metrics.answer_relevance(question, generated_answer)
        scores.append(answer_rel.score)
        details['answer_relevance'] = answer_rel.score
        
        # Faithfulness
        faithfulness = self.generation_metrics.faithfulness(generated_answer, retrieved_contexts)
        scores.append(faithfulness.score)
        details['faithfulness'] = faithfulness.score
        
        # Context precision
        context_prec = self.generation_metrics.context_precision(question, retrieved_contexts, generated_answer)
        scores.append(context_prec.score)
        details['context_precision'] = context_prec.score
        
        # Optional: Retrieval metrics if relevant docs provided
        if relevant_docs:
            retrieved_doc_ids = [f"doc_{i}" for i in range(len(retrieved_contexts))]  # Simplified
            precision = self.retrieval_metrics.precision_at_k(retrieved_doc_ids, relevant_docs, 5)
            scores.append(precision.score)
            details['retrieval_precision'] = precision.score
        
        # Optional: BLEU if reference answers provided
        if reference_answers:
            bleu = self.generation_metrics.bleu_score(generated_answer, reference_answers)
            scores.append(bleu.score)
            details['bleu'] = bleu.score
        
        # Calculate weighted average
        overall_score = statistics.mean(scores) if scores else 0.0
        
        return EvaluationResult(
            metric_name="RAG_Pipeline_Score",
            score=overall_score,
            details=details,
            explanation=f"Overall RAG pipeline score: {overall_score:.3f} (average of {len(scores)} metrics)"
        )


class RAGEvaluator:
    """Complete RAG evaluation system."""
    
    def __init__(self):
        self.retrieval_metrics = RetrievalMetrics()
        self.generation_metrics = GenerationMetrics()
        self.end_to_end_metrics = EndToEndMetrics()
    
    def evaluate_complete_rag(self, 
                             question: str,
                             retrieved_contexts: List[str],
                             generated_answer: str,
                             relevant_docs: List[str] = None,
                             reference_answers: List[str] = None,
                             relevance_scores: Dict[str, float] = None) -> RAGEvaluationSuite:
        """Perform complete RAG evaluation."""
        
        # Retrieval evaluation
        retrieval_results = {}
        if relevant_docs:
            retrieved_doc_ids = [f"doc_{i}" for i in range(len(retrieved_contexts))]
            
            retrieval_results['precision_at_5'] = self.retrieval_metrics.precision_at_k(
                retrieved_doc_ids, relevant_docs, 5
            )
            retrieval_results['recall_at_5'] = self.retrieval_metrics.recall_at_k(
                retrieved_doc_ids, relevant_docs, 5
            )
            retrieval_results['mrr'] = self.retrieval_metrics.mean_reciprocal_rank(
                retrieved_doc_ids, relevant_docs
            )
            
            if relevance_scores:
                retrieval_results['ndcg_at_5'] = self.retrieval_metrics.normalized_dcg(
                    retrieved_doc_ids, relevance_scores, 5
                )
        
        retrieval_results['context_relevance'] = self.retrieval_metrics.context_relevance(
            question, retrieved_contexts
        )
        
        # Generation evaluation
        generation_results = {
            'faithfulness': self.generation_metrics.faithfulness(generated_answer, retrieved_contexts),
            'answer_relevance': self.generation_metrics.answer_relevance(question, generated_answer),
            'context_precision': self.generation_metrics.context_precision(
                question, retrieved_contexts, generated_answer
            )
        }
        
        if reference_answers:
            generation_results['bleu'] = self.generation_metrics.bleu_score(
                generated_answer, reference_answers
            )
        
        # End-to-end evaluation
        end_to_end_results = {
            'rag_pipeline_score': self.end_to_end_metrics.rag_pipeline_score(
                question, retrieved_contexts, generated_answer, relevant_docs, reference_answers
            )
        }
        
        # Calculate overall score
        all_scores = []
        for results in [retrieval_results, generation_results, end_to_end_results]:
            all_scores.extend([result.score for result in results.values()])
        
        overall_score = statistics.mean(all_scores) if all_scores else 0.0
        
        # Create summary
        summary = {
            'question': question,
            'num_contexts': len(retrieved_contexts),
            'answer_length': len(generated_answer.split()),
            'overall_score': overall_score,
            'num_metrics': len(all_scores)
        }
        
        return RAGEvaluationSuite(
            retrieval_metrics=retrieval_results,
            generation_metrics=generation_results,
            end_to_end_metrics=end_to_end_results,
            overall_score=overall_score,
            summary=summary
        )


# Example usage and testing
if __name__ == "__main__":
    print("Testing RAG Evaluation Metrics")
    print("=" * 50)
    
    # Sample data for testing
    question = "What is machine learning?"
    retrieved_contexts = [
        "Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.",
        "Deep learning uses neural networks with multiple layers to process data.",
        "Python is a popular programming language used in data science."
    ]
    generated_answer = "Machine learning is a branch of artificial intelligence that allows computers to learn and make decisions from data without being explicitly programmed."
    relevant_docs = ["doc_0", "doc_1"]
    reference_answers = [
        "Machine learning is a method of data analysis that automates analytical model building using algorithms that learn from data.",
        "Machine learning is a subset of AI that enables computers to learn without explicit programming."
    ]
    
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Perform complete evaluation
    results = evaluator.evaluate_complete_rag(
        question=question,
        retrieved_contexts=retrieved_contexts,
        generated_answer=generated_answer,
        relevant_docs=relevant_docs,
        reference_answers=reference_answers
    )
    
    print(f"Overall Score: {results.overall_score:.3f}")
    print(f"\nSummary:")
    for key, value in results.summary.items():
        print(f"  {key}: {value}")
    
    print(f"\nRetrieval Metrics:")
    for metric_name, result in results.retrieval_metrics.items():
        print(f"  {metric_name}: {result.score:.3f} - {result.explanation}")
    
    print(f"\nGeneration Metrics:")
    for metric_name, result in results.generation_metrics.items():
        print(f"  {metric_name}: {result.score:.3f} - {result.explanation}")
    
    print(f"\nEnd-to-End Metrics:")
    for metric_name, result in results.end_to_end_metrics.items():
        print(f"  {metric_name}: {result.score:.3f} - {result.explanation}")
    
    print("=" * 50)
