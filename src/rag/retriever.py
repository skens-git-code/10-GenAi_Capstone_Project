"""
RetainIQ — RAG Retriever
Semantic retrieval from the e-commerce retention knowledge base using TF-IDF + cosine similarity.
No external API needed — runs fully locally.
"""
import json
import numpy as np
import os
from typing import List, Dict, Any
import re


def _load_knowledge_base() -> List[Dict[str, Any]]:
    """Load the retention strategy knowledge base."""
    kb_path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'ecommerce_retention_kb.json')
    kb_path = os.path.abspath(kb_path)
    with open(kb_path, 'r') as f:
        return json.load(f)


def _simple_tokenize(text: str) -> List[str]:
    """Simple tokenizer — lowercase and split on non-alphanumeric."""
    return re.findall(r'\b[a-z]{2,}\b', text.lower())


def _build_vocab(docs: List[str]) -> List[str]:
    vocab = set()
    for d in docs:
        vocab.update(_simple_tokenize(d))
    return sorted(vocab)


def _tfidf_vector(tokens: List[str], vocab: List[str], idf: np.ndarray) -> np.ndarray:
    word_index = {w: i for i, w in enumerate(vocab)}
    tf = np.zeros(len(vocab))
    for t in tokens:
        if t in word_index:
            tf[word_index[t]] += 1
    if len(tokens) > 0:
        tf /= len(tokens)
    return tf * idf


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class RetentionRetriever:
    """
    TF-IDF based retriever for retention strategies.
    Provides semantic matching without requiring any API or external library.
    """
    
    def __init__(self):
        self.knowledge_base = _load_knowledge_base()
        self._build_index()
    
    def _build_index(self):
        """Pre-compute TF-IDF vectors for all knowledge base documents."""
        raw_docs = []
        for item in self.knowledge_base:
            text = f"{item['title']} {item['strategy']} {item['category']} {item.get('trigger', '')} " \
                   f"{' '.join(item.get('action_items', []))}"
            raw_docs.append(text)
        
        self.vocab = _build_vocab(raw_docs)
        word_index = {w: i for i, w in enumerate(self.vocab)}
        N = len(raw_docs)
        
        # Compute IDF
        df = np.zeros(len(self.vocab))
        tokenized_docs = [_simple_tokenize(d) for d in raw_docs]
        for tokens in tokenized_docs:
            seen = set(tokens)
            for t in seen:
                if t in word_index:
                    df[word_index[t]] += 1
        self.idf = np.log((N + 1) / (df + 1)) + 1
        
        # Build document matrix
        self.doc_vectors = np.array([
            _tfidf_vector(tokens, self.vocab, self.idf)
            for tokens in tokenized_docs
        ])
    
    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant retention strategies for a given query.
        
        Args:
            query: Natural language query describing the customer's churn risk context
            top_k: Number of strategies to retrieve
            
        Returns:
            List of strategy dictionaries sorted by relevance
        """
        q_tokens = _simple_tokenize(query)
        q_vec = _tfidf_vector(q_tokens, self.vocab, self.idf)
        
        scores = [_cosine_similarity(q_vec, dv) for dv in self.doc_vectors]
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            item = dict(self.knowledge_base[idx])
            item['relevance_score'] = round(scores[idx], 4)
            results.append(item)
        
        return results
    
    def retrieve_by_trigger(self, trigger_key: str) -> List[Dict[str, Any]]:
        """Retrieve strategies matching a specific trigger condition."""
        return [s for s in self.knowledge_base if s.get('trigger') == trigger_key]


# Singleton for reuse
_retriever_instance = None

def get_retriever() -> RetentionRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = RetentionRetriever()
    return _retriever_instance
