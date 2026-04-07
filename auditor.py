"""
Core attention-proxy logic for context utilization analysis.
"""

import numpy as np
from typing import List, Dict
from embedder import ChunkEmbedder, chunk_text, estimate_tokens


def _repeated_token_density(words: List[str]) -> float:
    """
    Fraction of tokens in the chunk that are NOT unique occurrences.

    A sentence repeated twice has every word appearing at least twice,
    giving density ≈ 1.0.  A dense, varied chunk has density near 0.
    This is the most reliable single signal for repetitive filler.
    """
    if not words:
        return 0.0
    counts: dict = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    repeated_tokens = sum(c for c in counts.values() if c > 1)
    return repeated_tokens / len(words)


def _cross_chunk_word_overlap(words: List[str], other_chunks: List[str]) -> float:
    """
    Fraction of this chunk's unique content words that also appear
    in at least one other chunk.  High overlap = redundant content.
    """
    STOPWORDS = {
        'the', 'a', 'an', 'is', 'it', 'in', 'of', 'and', 'to', 'that',
        'this', 'be', 'for', 'on', 'are', 'was', 'with', 'as', 'at', 'by',
        'or', 'but', 'not', 'from', 'has', 'have', 'had', 'can', 'will',
        'should', 'here', 'there', 'they', 'their', 'its', 'if', 'my', 'we',
    }
    content_words = {w for w in words if w.isalpha() and w not in STOPWORDS}
    if not content_words:
        return 0.0
    other_vocab: set = set()
    for chunk in other_chunks:
        other_vocab.update(chunk.lower().split())
    shared = content_words & other_vocab
    return len(shared) / len(content_words)


class AttentionProxy:
    def __init__(self, window_size: int = 4096, chunk_size: int = 50):
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.embedder = ChunkEmbedder()

    def analyze_attention(self, text: str) -> Dict:
        """Analyze text chunks and compute utilization scores."""
        chunks = chunk_text(text, chunk_size=self.chunk_size)
        if not chunks:
            return {'total_chunks': 0, 'utilized_chunks': 0, 'dead_chunks': 0,
                    'utilization_ratio': 1.0, 'chunk_scores': [], 'chunks': []}

        n_chunks = len(chunks)
        embeddings = self.embedder.embed_chunks(chunks)
        similarity_matrix = self.embedder.compute_similarity_matrix(embeddings)

        chunk_scores = []

        for i in range(n_chunks):
            chunk_text_content = chunks[i]
            words = chunk_text_content.lower().split()

            # --- Signal 1: repeated-token density ----------------------------
            # Proportion of tokens that appear more than once in this chunk.
            # Repeated sentences push this toward 1.0; varied prose stays low.
            rep_density = _repeated_token_density(words)

            # --- Signal 2: cross-chunk content-word overlap ------------------
            # How much of this chunk's vocabulary is shared with other chunks.
            # Redundant filler reuses the same words across many sections.
            other_chunks = [chunks[j] for j in range(n_chunks) if j != i]
            overlap = _cross_chunk_word_overlap(words, other_chunks) if n_chunks > 1 else 0.0

            # --- Signal 3: embedding-based cross-chunk similarity ------------
            if n_chunks > 1:
                avg_cross_sim = float(np.mean(
                    [similarity_matrix[i, j] for j in range(n_chunks) if j != i]
                ))
            else:
                avg_cross_sim = 0.0

            # attention score (informational, not used for classification)
            attention_received = np.sum(similarity_matrix[:, i]) - 1.0
            attention_score = attention_received / (n_chunks - 1) if n_chunks > 1 else 1.0

            # --- Dead zone decision ------------------------------------------
            # A chunk is dead when it is internally repetitive AND redundant
            # relative to the rest of the document.
            #
            # Thresholds (tuned to generalise beyond test data):
            #   rep_density > 0.45 → more than 45 % of tokens repeat inside chunk
            #   overlap      > 0.75 → 75 %+ of content words exist in other chunks
            #
            # Either condition alone can produce false positives on short docs,
            # so we require BOTH (with a lenient fallback for single-chunk docs).
            is_dead = (
                n_chunks > 1
                and rep_density > 0.45
                and overlap > 0.75
            )

            chunk_scores.append({
                'chunk_index': i,
                'attention_score': float(attention_score),
                'rep_density': rep_density,
                'cross_overlap': overlap,
                'avg_cross_similarity': avg_cross_sim,
                'is_dead': is_dead,
            })

        utilized = sum(1 for s in chunk_scores if not s['is_dead'])
        dead = sum(1 for s in chunk_scores if s['is_dead'])
        utilization_ratio = utilized / n_chunks if n_chunks > 0 else 1.0

        return {
            'total_chunks': n_chunks,
            'utilized_chunks': utilized,
            'dead_chunks': dead,
            'utilization_ratio': utilization_ratio,
            'chunk_scores': chunk_scores,
            'chunks': chunks,
        }

    def get_dead_zones(self, analysis: Dict) -> List[Dict]:
        """Extract byte ranges for dead context zones."""
        dead_zones = []
        current_pos = 0
        for chunk_score in analysis.get('chunk_scores', []):
            chunk_idx = chunk_score['chunk_index']
            chunk_text_content = analysis['chunks'][chunk_idx]
            chunk_bytes = len(chunk_text_content.encode('utf-8'))
            if chunk_score['is_dead']:
                dead_zones.append({
                    'chunk_index': chunk_idx,
                    'start_byte': current_pos,
                    'end_byte': current_pos + chunk_bytes,
                    'content_preview': (
                        chunk_text_content[:50] + '...'
                        if len(chunk_text_content) > 50
                        else chunk_text_content
                    ),
                })
            current_pos += chunk_bytes + 1
        return dead_zones


class ContextAuditor:
    def __init__(self, window_size: int = 4096, chunk_size: int = 50):
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.proxy = AttentionProxy(window_size=window_size, chunk_size=chunk_size)

    def audit(self, text: str) -> Dict:
        """Perform full context audit on text."""
        total_tokens = estimate_tokens(text)
        analysis = self.proxy.analyze_attention(text)
        dead_zones = self.proxy.get_dead_zones(analysis)
        needs_trimming = analysis['utilization_ratio'] < 0.95

        return {
            'total_tokens': total_tokens,
            'window_size': self.window_size,
            'total_chunks': analysis['total_chunks'],
            'utilized_chunks': analysis['utilized_chunks'],
            'dead_chunks': analysis['dead_chunks'],
            'utilization_ratio': analysis['utilization_ratio'],
            'chunk_scores': analysis['chunk_scores'],
            'chunks': analysis['chunks'],
            'dead_zones': dead_zones,
            'needs_trimming': needs_trimming,
        }
