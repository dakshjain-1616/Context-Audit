"""
Embedder module for chunk embedding and cosine similarity computation.
Uses numpy for vector operations and faiss for efficient similarity search.
"""

import numpy as np
import faiss
from typing import List, Tuple, Dict


class ChunkEmbedder:
    """
    Embeds text chunks into vector space and computes cosine similarities.
    Uses a simple token-based embedding approach for demonstration.
    """
    
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.index = None
        
    def _create_embedding(self, text: str) -> np.ndarray:
        features = np.zeros(self.embedding_dim)
        # Character frequency features (first 64 dims)
        for idx, char in enumerate(text[:256]):
            feature_idx = ord(char) % 64
            features[feature_idx] += 1
        # Word-based features (next 32 dims)
        words = text.lower().split()
        for i, word in enumerate(words[:32]):
            feature_idx = 64 + (i % 32)
            features[feature_idx] += len(word) / 10.0
        # Position/length features (last 32 dims)
        features[96] = len(text) / 1000.0
        features[97] = text.count('.') / 10.0
        features[98] = text.count(',') / 10.0
        features[99] = text.count('\n') / 10.0
        for i in range(100, self.embedding_dim):
            if text and i < len(text):
                features[i] = ord(text[i]) / 1000.0
        # Normalize to unit vector for cosine similarity
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features
    
    def embed_chunks(self, chunks: List[str]) -> np.ndarray:
        return np.array([self._create_embedding(chunk) for chunk in chunks])
    
    def compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        return np.dot(embeddings, embeddings.T)
    
    def find_similar_chunks(self, query_embedding: np.ndarray, 
                            embeddings: np.ndarray, top_k: int = 5):
        similarities = np.dot(embeddings, query_embedding)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return list(top_indices), list(similarities[top_indices])
    
    def build_faiss_index(self, embeddings: np.ndarray) -> faiss.IndexFlatIP:
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 0) -> List[str]:
    tokens = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i:i + chunk_size]
        if chunk_tokens:
            chunks.append(' '.join(chunk_tokens))
    return chunks


def estimate_tokens(text: str) -> int:
    return len(text.split())