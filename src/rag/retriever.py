"""
RetainIQ — RAG Retriever
━━━━━━━━━━━━━━━━━━━━━━━━
Semantic retrieval from the e-commerce retention knowledge base
using TF-IDF vectorisation + cosine similarity.

Fully local — no external APIs or embedding models required.
The retriever is built as a singleton for efficient reuse
across multiple pipeline invocations within the same session.
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
import json
import os
import re
from typing import List, Dict, Any

import numpy as np


# ══════════════════════════════════════════════════════════════
# KNOWLEDGE BASE LOADER
# ══════════════════════════════════════════════════════════════
def _load_knowledge_base() -> List[Dict[str, Any]]:
    """
    Load the retention strategy knowledge base JSON file.

    The path is resolved relative to this file so it works
    regardless of the working directory the app is launched from.

    Returns:
        List of strategy dictionaries.
    """
    kb_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'ecommerce_retention_kb.json')
    )
    with open(kb_path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


# ══════════════════════════════════════════════════════════════
# TF-IDF UTILITY FUNCTIONS
# Custom implementation — avoids scikit-learn dependency
# for the retrieval component.
# ══════════════════════════════════════════════════════════════
def _tokenize(text: str) -> List[str]:
    """
    Minimal tokeniser: lowercase + extract word tokens (≥ 2 chars).
    Strips punctuation and numbers.
    """
    return re.findall(r'\b[a-z]{2,}\b', text.lower())


def _build_vocabulary(documents: List[str]) -> List[str]:
    """Build a sorted vocabulary list from a corpus of documents."""
    vocab: set = set()
    for doc in documents:
        vocab.update(_tokenize(doc))
    return sorted(vocab)


def _compute_tfidf_vector(
    tokens: List[str],
    vocabulary: List[str],
    idf_weights: np.ndarray
) -> np.ndarray:
    """
    Compute a TF-IDF vector for a tokenised document.

    Args:
        tokens:      List of tokens from the document.
        vocabulary:  Ordered vocabulary list.
        idf_weights: Pre-computed IDF weight array.

    Returns:
        TF-IDF numpy array of shape (len(vocabulary),).
    """
    word_to_index = {word: idx for idx, word in enumerate(vocabulary)}
    tf = np.zeros(len(vocabulary))

    for token in tokens:
        if token in word_to_index:
            tf[word_to_index[token]] += 1

    if tokens:
        tf /= len(tokens)  # Normalise term frequencies

    return tf * idf_weights


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two non-zero vectors.

    Returns:
        Similarity score in [0, 1]; 0.0 if either vector is zero.
    """
    norm_a, norm_b = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# ══════════════════════════════════════════════════════════════
# RETENTION RETRIEVER CLASS
# Builds a TF-IDF index over the knowledge base at init time.
# Provides a simple .retrieve() method for semantic lookup.
# ══════════════════════════════════════════════════════════════
class RetentionRetriever:
    """
    TF-IDF semantic retriever for e-commerce retention strategies.

    Each KB entry is indexed by concatenating its title, strategy
    text, category, trigger conditions, and action items.
    Queries are matched via cosine similarity against this index.
    """

    def __init__(self):
        self.knowledge_base = _load_knowledge_base()
        self._build_tfidf_index()

    def _build_tfidf_index(self):
        """
        Pre-compute TF-IDF document vectors for all KB entries.
        Called once at instantiation.
        """
        # Concatenate all relevant text fields per strategy
        raw_documents = []
        for entry in self.knowledge_base:
            doc_text = (
                f"{entry['title']} "
                f"{entry['strategy']} "
                f"{entry['category']} "
                f"{entry.get('trigger', '')} "
                f"{' '.join(entry.get('action_items', []))}"
            )
            raw_documents.append(doc_text)

        # Build vocabulary
        self.vocabulary = _build_vocabulary(raw_documents)
        word_to_index   = {w: i for i, w in enumerate(self.vocabulary)}
        n_documents     = len(raw_documents)

        # Compute IDF weights (smoothed)
        tokenised_docs = [_tokenize(doc) for doc in raw_documents]
        document_freq  = np.zeros(len(self.vocabulary))

        for tokens in tokenised_docs:
            for unique_token in set(tokens):
                if unique_token in word_to_index:
                    document_freq[word_to_index[unique_token]] += 1

        self.idf_weights = np.log((n_documents + 1) / (document_freq + 1)) + 1

        # Pre-compute document TF-IDF matrix
        self.document_vectors = np.array([
            _compute_tfidf_vector(tokens, self.vocabulary, self.idf_weights)
            for tokens in tokenised_docs
        ])

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant retention strategies for a query.

        Args:
            query:  Natural language string describing the customer's context.
            top_k:  Number of strategies to return.

        Returns:
            List of strategy dicts sorted by descending relevance score.
            Each dict contains an added 'relevance_score' key.
        """
        query_tokens = _tokenize(query)
        query_vector = _compute_tfidf_vector(query_tokens, self.vocabulary, self.idf_weights)

        scores      = [_cosine_similarity(query_vector, dv) for dv in self.document_vectors]
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            entry = dict(self.knowledge_base[idx])
            entry['relevance_score'] = round(scores[idx], 4)
            results.append(entry)

        return results

    def retrieve_by_trigger(self, trigger_key: str) -> List[Dict[str, Any]]:
        """
        Return all strategies that match a specific trigger condition key.

        Args:
            trigger_key: String trigger identifier (e.g. 'high_cart_abandonment').

        Returns:
            Filtered list of matching strategy dicts.
        """
        return [
            entry for entry in self.knowledge_base
            if entry.get('trigger') == trigger_key
        ]


# ══════════════════════════════════════════════════════════════
# SINGLETON ACCESSOR
# The retriever is expensive to construct (builds TF-IDF index).
# We cache a single instance so it is built only once per process.
# ══════════════════════════════════════════════════════════════
_retriever_singleton: RetentionRetriever | None = None


def get_retriever() -> RetentionRetriever:
    """
    Return the shared RetentionRetriever singleton.
    Instantiated on first call; returned from cache thereafter.
    """
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = RetentionRetriever()
    return _retriever_singleton
