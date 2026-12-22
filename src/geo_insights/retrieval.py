"""Hybrid retrieval for RAG: BM25 (keyword) + dense vectors (semantic), fused with Reciprocal Rank
Fusion, then reranked, then packed into a token budget.

Backends
  Keyword: Okapi BM25 implemented here (rank_bm25 gives the same scores).
  Dense:   default is LSA embeddings (TF-IDF -> TruncatedSVD), which run offline. If
           sentence-transformers is installed, set GEO_EMBEDDER=st to use all-MiniLM-L6-v2;
           on Google Cloud, Vertex AI text embeddings plug in through the same `Embedder` interface.
  Vector index: an in-memory cosine index (NumPy). If chromadb is installed, ChromaIndex is used
           instead when GEO_VECTOR_DB=chroma.

    from geo_insights.retrieval import HybridRetriever
    r = HybridRetriever()
    hits = r.search("how much is the idle fee", k=3, mode="hybrid_rerank")
"""
import math
import os
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .rag import Chunk, load_chunks

TOKEN_RE = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    """Tiny suffix stripper: enough to match fee/fees, charging/charge, delayed/delay."""
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str):
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


# ----------------------------------------------------------------------------- keyword
class BM25:
    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], float)
        self.avgdl = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            out[i] = s
        return out


# ----------------------------------------------------------------------------- dense
class Embedder:
    """Interface: fit(corpus) once, then encode(texts) -> L2-normalised vectors."""

    def fit(self, corpus):
        return self

    def encode(self, texts) -> np.ndarray:
        raise NotImplementedError


class LSAEmbedder(Embedder):
    """Latent Semantic Analysis embeddings: TF-IDF (word + bigram) projected to a dense space."""

    def __init__(self, dims: int = 48, seed: int = 0):
        self.dims, self.seed = dims, seed

    def fit(self, corpus):
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        x = self.vec.fit_transform(corpus)
        self.svd = TruncatedSVD(n_components=min(self.dims, x.shape[1] - 1, x.shape[0] - 1), random_state=self.seed)
        self.svd.fit(x)
        return self

    def encode(self, texts):
        z = self.svd.transform(self.vec.transform(texts))
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


class SentenceTransformerEmbedder(Embedder):  # pragma: no cover - needs the model download
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))


class NumpyIndex:
    """Exact cosine-similarity vector index (vectors are pre-normalised)."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors

    def query(self, qvec: np.ndarray) -> np.ndarray:
        return self.vectors @ qvec


class ChromaIndex:  # pragma: no cover - optional dependency
    def __init__(self, vectors: np.ndarray, ids):
        import chromadb
        self.col = chromadb.Client().get_or_create_collection("kb", metadata={"hnsw:space": "cosine"})
        self.col.upsert(ids=list(ids), embeddings=vectors.tolist())
        self.ids = list(ids)

    def query(self, qvec):
        res = self.col.query(query_embeddings=[qvec.tolist()], n_results=len(self.ids))
        sims = {i: 1 - d for i, d in zip(res["ids"][0], res["distances"][0])}
        return np.array([sims.get(i, 0.0) for i in self.ids])


# ----------------------------------------------------------------------------- fusion + rerank
def rrf(rank_lists, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) across retrievers."""
    n = len(rank_lists[0])
    fused = np.zeros(n)
    for order in rank_lists:
        for rank, idx in enumerate(order):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused


@dataclass
class RerankWeights:
    # defaults = weights tuned on the dev split by scripts/run_retrieval_eval.py
    fused: float = 1.0      # hybrid RRF score (scaled)
    heading: float = 0.3    # share of query terms found in the section heading
    coverage: float = 0.4   # share of query terms found anywhere in the chunk
    phrase: float = 0.0     # an adjacent query bigram appears verbatim


def rerank_features(query: str, chunk: Chunk):
    q = [t for t in tokenize(query)]
    if not q:
        return 0.0, 0.0, 0.0
    qs = set(q)
    head, body = set(tokenize(chunk.section)), set(tokenize(chunk.section + " " + chunk.text))
    bigrams = {" ".join(p) for p in zip(q, q[1:])}
    body_text = " ".join(tokenize(chunk.text))
    return (len(qs & head) / len(qs), len(qs & body) / len(qs),
            float(any(b in body_text for b in bigrams)))


# ----------------------------------------------------------------------------- retriever
@dataclass
class Hit:
    chunk: Chunk
    score: float


class HybridRetriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(self, chunks=None, embedder: Embedder | None = None, weights: RerankWeights | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        docs = [f"{c.section}. {c.text}" for c in self.chunks]
        self.bm25 = BM25(docs)
        if embedder is None:
            embedder = SentenceTransformerEmbedder() if os.environ.get("GEO_EMBEDDER") == "st" else LSAEmbedder()
        self.embedder = embedder.fit(docs)
        vecs = self.embedder.encode(docs)
        if os.environ.get("GEO_VECTOR_DB") == "chroma":  # pragma: no cover
            self.index = ChromaIndex(vecs, [f"c{i}" for i in range(len(docs))])
        else:
            self.index = NumpyIndex(vecs)
        self.weights = weights or RerankWeights()

    def _scores(self, query, mode):
        bm = self.bm25.scores(query)
        dn = self.index.query(self.embedder.encode([query])[0])
        if mode == "bm25":
            return bm
        if mode == "dense":
            return dn
        fused = rrf([np.argsort(-bm), np.argsort(-dn)])
        if mode == "hybrid":
            return fused
        w = self.weights
        out = np.zeros(len(self.chunks))
        top = np.argsort(-fused)[:10]  # rerank only the top candidates, like a cross-encoder would
        for i in top:
            h, c, p = rerank_features(query, self.chunks[i])
            out[i] = w.fused * fused[i] * 30 + w.heading * h + w.coverage * c + w.phrase * p
        return out

    def search(self, query: str, k: int = 3, mode: str = "hybrid_rerank"):
        if mode not in self.MODES:
            raise ValueError(mode)
        s = self._scores(query, mode)
        order = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in order]

    def grounding_score(self, query: str) -> float:
        """Best share of query terms supported by any retrieved chunk (0..1). Used to abstain."""
        hits = self.search(query, k=3)
        return max((rerank_features(query, h.chunk)[1] for h in hits), default=0.0)


# ----------------------------------------------------------------------------- context window
def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


def pack_context(hits, budget_tokens: int = 300, min_new_terms: float = 0.3):
    """Fit retrieved chunks into a token budget for the LLM prompt.

    Keeps rank order, skips near-duplicates (less than 30% new terms), truncates the last chunk
    that does not fully fit, and returns the packed text with a citation per chunk.
    """
    packed, used, seen = [], 0, set()
    for h in hits:
        terms = set(tokenize(h.chunk.text))
        if seen and len(terms - seen) / max(1, len(terms)) < min_new_terms:
            continue
        text = h.chunk.text
        cost = approx_tokens(text)
        if used + cost > budget_tokens:
            remaining_words = int((budget_tokens - used) / 1.3) - 1
            if remaining_words < 15:
                break
            text = " ".join(text.split()[:remaining_words]) + " ..."
            cost = approx_tokens(text)
        packed.append(f"[{h.chunk.citation}] {text}")
        used += cost
        seen |= terms
    return "\n".join(packed), used
