"""Immutable FAISS snapshots with JSON metadata; no pickle deserialization."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid
import faiss
import numpy as np
from langchain_core.documents import Document
from .loaders import EXTENSIONS, digest, load_document
from .chunking import chunk_documents

@dataclass
class Snapshot:
    index: object
    documents: list
    manifest: dict
    signature: dict
    generation: str

def signature(settings, embedder):
    return {"version": 1, "embedding": embedder.fingerprint, "strategy": settings.strategy,
            "chunk_size": settings.chunk_size, "overlap": settings.overlap}

class Store:
    def __init__(self, directory: Path):
        self.directory = directory
    def load(self):
        pointer = self.directory / "CURRENT"
        if not pointer.exists():
            return None
        generation = pointer.read_text().strip()
        if not generation or not all(c in "0123456789abcdef" for c in generation):
            raise ValueError("Invalid index snapshot identifier")
        root = self.directory / generation
        payload = json.loads((root / "metadata.json").read_text())
        index_file = root / "index.faiss"
        if digest(index_file.read_bytes()) != payload["index_sha256"]:
            raise ValueError("Index checksum mismatch")
        index = faiss.read_index(str(index_file))
        docs = [Document(page_content=d["text"], metadata=d["metadata"]) for d in payload["documents"]]
        if index.ntotal != len(docs) or len({d.metadata["chunk_id"] for d in docs}) != len(docs):
            raise ValueError("Index metadata misalignment")
        return Snapshot(index, docs, payload["manifest"], payload["signature"], generation)
    def save(self, index, docs, manifest, sig):
        self.directory.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        staging = Path(tempfile.mkdtemp(dir=self.directory, prefix=".stage-"))
        try:
            index_file = staging / "index.faiss"
            faiss.write_index(index, str(index_file))
            payload = {"signature":sig, "manifest":manifest, "index_sha256":digest(index_file.read_bytes()),
                       "documents":[{"text":d.page_content,"metadata":d.metadata} for d in docs]}
            (staging / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            staging.rename(self.directory / generation)
            pointer = self.directory / (".CURRENT-" + generation)
            pointer.write_text(generation)
            os.replace(pointer, self.directory / "CURRENT")
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        # Old snapshots are intentionally retained until operator prunes them offline.
        return generation

def read_permissions(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ACL manifest must be an object")
    for source, roles in data.items():
        if not isinstance(roles, list) or not all(isinstance(a,str) and a for a in roles):
            raise ValueError(f"Invalid roles for {source}")
    return data

def reindex(settings, embedder, force=False):
    """Sync directory into a new snapshot; reuse unchanged vectors, remove deleted sources."""
    store = Store(settings.data / "index")
    old = store.load()
    sig = signature(settings, embedder)
    compatible = old is not None and old.signature == sig and not force
    acl = read_permissions(settings.acl)
    if not settings.corpus.is_dir():
        raise FileNotFoundError(settings.corpus)
    files = {p.relative_to(settings.corpus).as_posix():p for p in settings.corpus.rglob("*")
             if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS
             and p.resolve().is_relative_to(settings.corpus.resolve())}
    manifest = {s: {"sha256": digest(p.read_bytes()), "permissions": sorted(set(acl.get(s, [])))}
                for s,p in files.items()}
    if compatible and old.manifest == manifest:
        return {"generation":old.generation, "changed":0, "deleted":0, "reused_chunks":len(old.documents), "chunks":len(old.documents), "cache_hits":0,"cache_misses":0}
    changed = {s for s,m in manifest.items() if not compatible or old.manifest.get(s)!=m}
    deleted = set(old.manifest if old else {}) - set(manifest)
    docs, vectors = [], []
    if compatible:
        for i, doc in enumerate(old.documents):
            if doc.metadata["source"] in manifest and doc.metadata["source"] not in changed:
                docs.append(doc)
                vectors.append(old.index.reconstruct(i))
    reused = len(docs)
    new_docs = []
    for source in sorted(changed):
        loaded = load_document(files[source], source, manifest[source]["permissions"])
        new_docs.extend(chunk_documents(loaded, settings.strategy, settings.chunk_size, settings.overlap, embedder))
    if new_docs:
        vectors.extend(embedder.embed([d.metadata["section"] + "\n"+d.page_content for d in new_docs]))
        docs.extend(new_docs)
    if not vectors:
        dim = old.index.d if compatible else len(embedder.embed(["dimension probe"])[0])
        index = faiss.IndexFlatIP(dim)
    else:
        matrix = np.ascontiguousarray(np.stack(vectors),dtype=np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
    generation = store.save(index, docs, manifest, sig)
    return {"generation":generation, "changed":len(changed), "deleted":len(deleted),
            "reused_chunks":reused, "chunks":len(docs), "cache_hits":embedder.hits,"cache_misses":embedder.misses}
