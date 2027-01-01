"""Normalized embedding providers with a persistent content-addressed cache."""
import hashlib
import re
import sqlite3
from pathlib import Path
import httpx
import numpy as np

STOP = set("a an the is are was were be been being to of in on at for with by from as and or it this that what which when where who how why can could should would do does did give me tell about please".split())

def terms(text: str):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding array")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.ascontiguousarray(matrix / np.maximum(norms, 1e-12), dtype=np.float32)

class HashEmbedder:
    """Deterministic lexical baseline, not a learned semantic model."""
    fingerprint = "hash-lexical-v1:1024"
    dimension = 1024
    def embed(self, texts):
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = terms(text)
            for token in tokens + [a+"_"+b for a,b in zip(tokens,tokens[1:])]:
                h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
                result[i, h % self.dimension] += 1 if h >> 63 else -1
        return normalize(result)

class OllamaEmbedder:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model
        # Model identity includes the actual installed digest, not just a mutable tag.
        response = httpx.get(self.url + "/api/tags", timeout=10, trust_env=False)
        response.raise_for_status()
        name = model if ":" in model else model + ":latest"
        match = next((m for m in response.json()["models"] if m["name"] == name), None)
        if match is None:
            raise ValueError(f"Ollama embedding model {name} not installed")
        self.fingerprint = f"ollama:{name}:{match['digest']}"
    def embed(self, texts):
        with httpx.Client(timeout=90, trust_env=False) as client:
            response = client.post(self.url + "/api/embed", json={"model": self.model, "input": list(texts), "truncate": False})
            response.raise_for_status()
            vectors = normalize(response.json()["embeddings"])
            if len(vectors) != len(texts):
                raise ValueError("Ollama returned unexpected embedding count")
            return vectors

class CachedEmbedder:
    def __init__(self, provider, cache: Path):
        self.provider = provider
        self.fingerprint = provider.fingerprint
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache = cache
        self.hits = self.misses = 0
        with sqlite3.connect(cache) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
    def embed(self, texts):
        texts = list(texts)
        if not texts:
            raise ValueError("Cannot embed empty batch")
        keys = [hashlib.sha256((self.fingerprint+"\0"+t).encode()).hexdigest() for t in texts]
        rows = {}
        missing = {}
        with sqlite3.connect(self.cache, timeout=30) as conn:
            for key, text in zip(keys, texts):
                row = conn.execute("SELECT vector FROM embeddings WHERE key=?", (key,)).fetchone()
                if row:
                    rows[key] = np.frombuffer(row[0], dtype=np.float32)
                    self.hits += 1
                else:
                    missing[key] = text
            for offset in range(0, len(missing), 32):
                batch = list(missing.items())[offset:offset+32]
                vectors = self.provider.embed([t for _,t in batch])
                for (k,_), v in zip(batch, vectors):
                    rows[k] = v
                    conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?)", (k, v.tobytes()))
                    self.misses += 1
        return np.stack([rows[k] for k in keys]).astype(np.float32)

def create_embedder(settings):
    provider = HashEmbedder() if settings.embedding == "hash" else OllamaEmbedder(settings.ollama_url, settings.embedding_model)
    return CachedEmbedder(provider, settings.data / "embeddings.sqlite3")
