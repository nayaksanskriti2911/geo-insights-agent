"""Retrieval over the knowledge base (kb/*.md) for policy and how-to questions.

Local default: TF-IDF vectors (scikit-learn) + cosine similarity, so the project runs offline.
On Google Cloud the same interface can be backed by Vertex AI text embeddings and a vector
index (see docs/GCP_DEPLOYMENT.md); only `Retriever.search` changes.
"""
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import KB_DIR


@dataclass
class Chunk:
    doc: str
    section: str
    text: str

    @property
    def citation(self):
        return f"{self.doc} > {self.section}"


def load_chunks(kb_dir=KB_DIR):
    """Split each markdown file into one chunk per '## ' section."""
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        title, section, buf = path.stem, None, []
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                if section and buf:
                    chunks.append(Chunk(path.name, section, " ".join(buf).strip()))
                section, buf = line[3:].strip(), []
            elif line.startswith("# "):
                title = line[2:].strip()
            elif line.strip():
                buf.append(line.strip())
        if section and buf:
            chunks.append(Chunk(path.name, section, " ".join(buf).strip()))
    return chunks


class Retriever:
    def __init__(self, kb_dir=KB_DIR):
        self.chunks = load_chunks(kb_dir)
        docs = [f"{c.section} {c.section} {c.text}" for c in self.chunks]  # weight the heading
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(docs)

    def search(self, query: str, k: int = 2, min_score: float = 0.05):
        q = self.vec.transform([re.sub(r"[^\w\s]", " ", query.lower())])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]
