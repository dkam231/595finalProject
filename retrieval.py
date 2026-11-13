"""Small persistent evidence index with temporal filtering before top-k selection."""
from __future__ import annotations

import json
from pathlib import Path

from data import key_name
from utils import read_jsonl, stable_hash, write_json


def eligible_document(doc: dict, example: dict, strict: bool = True) -> bool:
    requested = {key_name(c) for c in (example.get("companies") or [example.get("company", "")]) if c}
    available = {key_name(c) for c in (doc.get("companies") or [doc.get("company", "")]) if c}
    available.update(key_name(s) for s in doc.get("symbols", []))
    if requested and not requested.intersection(available):
        return False
    cutoff, timestamp = example.get("cutoff"), doc.get("timestamp")
    if strict and (not cutoff or not timestamp):
        return False
    return not cutoff or bool(timestamp and timestamp <= cutoff)


def format_evidence(documents: list[dict]) -> str:
    return "\n\n".join(f"[{d['id']}] company={', '.join(d.get('companies') or [d['company']])} date={d['timestamp']} "
                        f"type={d['source_type']} timestamp_basis={d.get('timestamp_basis')}\n{d['text']}"
                        for d in documents) or "No eligible evidence. State insufficient evidence."


class Retriever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.index_dir = Path(cfg["paths"]["artifacts"]) / "cache/retrieval"
        self.documents = read_jsonl(Path(cfg["paths"]["data"]) / "processed/documents.jsonl")
        if not self.documents:
            raise ValueError("No prepared documents. Run prepare first.")
        self.identity = stable_hash({"documents": self.documents, "settings": cfg["retrieval"],
                                     "strict": cfg["data"]["strict_temporal"]})
        self.mode = "lexical"
        self.vectorizer = self.matrix = self.embedder = self.index = None

    def _embedding_path(self) -> Path | None:
        configured = self.cfg["retrieval"].get("embedding_path")
        if configured:
            p = Path(configured)
            p = p if p.is_absolute() else Path(self.cfg["paths"]["models"]) / p
            if not p.is_dir():
                raise FileNotFoundError(f"Configured embedding checkpoint missing: {p}")
            return p
        from models import discover_checkpoints
        if not Path(self.cfg["paths"]["models"]).is_dir():
            return None
        candidates = [m for m in discover_checkpoints(self.cfg["paths"]["models"],
                                                      self.cfg["models"]["discovery_depth"])
                      if m["role"] == "embedding" and m["backend"] == "hf"]
        if len(candidates) > 1:
            raise ValueError("Multiple embeddings found. Set retrieval.embedding_path.")
        return Path(candidates[0]["path"]) if candidates else None

    def build(self) -> dict:
        import numpy as np
        mode = self.cfg["retrieval"]["mode"]
        if mode not in {"auto", "lexical", "dense"}:
            raise ValueError("retrieval.mode must be auto, lexical or dense")
        embedding = self._embedding_path() if mode != "lexical" else None
        if mode == "dense" and embedding is None:
            raise ValueError("Dense retrieval requested but no local embedding checkpoint found")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        texts = [d["text"] for d in self.documents]
        if embedding:
            # A present but incompatible checkpoint/dependency is an error, not a silent fallback.
            import faiss
            from sentence_transformers import SentenceTransformer
            from models import describe
            device = self.cfg["retrieval"].get("device", "cpu")
            if self.cfg["models"].get("require_gpu", False):
                import torch
                if not str(device).startswith("cuda") or not torch.cuda.is_available():
                    raise RuntimeError("GPU-only embedding inference requires retrieval.device: cuda "
                                       "and a visible CUDA device")
            self.embedder = SentenceTransformer(str(embedding), local_files_only=True, device=device)
            self.identity = stable_hash([self.identity, describe(embedding, "hf")["identity"]])
            vectors_path = self.index_dir / (self.identity + ".npy")
            vectors = (np.load(vectors_path, allow_pickle=False) if vectors_path.exists() else
                       self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False))
            vectors = np.asarray(vectors, dtype="float32")
            if not vectors_path.exists():
                np.save(vectors_path, vectors, allow_pickle=False)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            self.mode = "dense"
        else:
            from scipy.sparse import load_npz, save_npz
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                              token_pattern=r"(?u)\b\w+\b")
            # Fit deterministically. Persist sparse matrices without unsafe pickle loading.
            matrix = self.vectorizer.fit_transform(texts)
            path = self.index_dir / (self.identity + ".npz")
            self.matrix = load_npz(path) if path.exists() else matrix
            if not path.exists():
                save_npz(path, matrix)
        report = {"identity": self.identity, "mode": self.mode, "documents": len(texts),
                  "embedding_path": str(embedding) if embedding else None}
        write_json(self.index_dir / "index_manifest.json", report)
        return report

    def search(self, query: str, example: dict, top_k: int | None = None,
               source_type: str | None = None) -> list[dict]:
        import numpy as np
        if self.matrix is None and self.index is None:
            self.build()
        indices = [i for i, d in enumerate(self.documents)
                   if eligible_document(d, example, self.cfg["data"]["strict_temporal"])
                   and (not source_type or d["source_type"] == source_type)]
        if not indices:
            return []
        top_k = top_k or self.cfg["retrieval"]["top_k"]
        key = stable_hash([self.identity, query, example, top_k, source_type])
        cache = self.index_dir / (key + ".json")
        if cache.exists():
            return json.loads(cache.read_text())
        if self.mode == "dense":
            import faiss
            q = np.asarray(self.embedder.encode([query], normalize_embeddings=True), dtype="float32")
            # Build a small eligible subset index BEFORE ranking, even if global future docs dominate.
            vectors = np.stack([self.index.reconstruct(i) for i in indices])
            subset = faiss.IndexFlatIP(vectors.shape[1])
            subset.add(vectors)
            values, positions = subset.search(q, min(top_k, len(indices)))
            ranked = [(indices[int(p)], float(s)) for s, p in zip(values[0], positions[0]) if p >= 0]
        else:
            scores = (self.matrix[indices] @ self.vectorizer.transform([query]).T).toarray().ravel()
            order = np.argsort(-scores, kind="stable")[:top_k]
            ranked = [(indices[int(i)], float(scores[i])) for i in order if scores[i] > 0]
        results = [{**self.documents[i], "score": score} for i, score in ranked]
        write_json(cache, results)
        return results
