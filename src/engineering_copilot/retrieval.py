"""Filter before searching, rank by vector/BM25/RRF then rerank candidates."""
from dataclasses import dataclass
from collections import Counter
import math
import faiss
import numpy as np
from .embeddings import terms

@dataclass
class Hit:
    doc: object
    score: float
    similarity: float
    coverage: float

def allowed(doc, groups, filters):
    m = doc.metadata
    permissions = set(m.get("permissions", []))
    return bool(permissions & (set(groups)|{"public"})) and all(m.get(k)==v for k,v in filters.items())

def lexical(text):
    return Counter(terms(text))

def coverage(query, text):
    q = set(terms(query))
    return len(q & set(terms(text))) / len(q) if q else 0.0

def bm25(query, texts):
    counts = [lexical(t) for t in texts]
    N = len(texts)
    avg = sum(sum(c.values()) for c in counts)/max(N,1) or 1
    result = [0.0]*N
    for t in set(terms(query)):
        df = sum(t in c for c in counts)
        idf = math.log(1 + (N-df+.5)/(df+.5))
        for i,c in enumerate(counts):
            f = c[t]; length = sum(c.values())
            result[i] += idf * f*2.2/(f+1.2*(.25+.75*length/avg))
    return result

class Retriever:
    def __init__(self, snapshot, embedder, candidate_k=20):
        self.snapshot,self.embedder,self.candidate_k=snapshot,embedder,candidate_k

    def search(self, query, groups=(), filters=None, top_k=5, mode="hybrid", rerank=True):
        if mode not in {"vector","keyword","hybrid"} or not 1 <= top_k <= 50:
            raise ValueError("Invalid retrieval settings")
        filters = filters or {}
        if set(filters) - {"source","section","page","document_id"}:
            raise ValueError("Unsupported metadata filter")
        eligible = [i for i,d in enumerate(self.snapshot.documents) if allowed(d,groups,filters)]
        if not eligible or not terms(query):
            return []
        docs = [self.snapshot.documents[i] for i in eligible]
        texts = [d.metadata["section"]+" "+d.page_content for d in docs]
        k = min(len(docs), max(self.candidate_k,top_k))
        similarity = {}
        vector_order = []
        if mode in {"vector","hybrid"}:
            q = self.embedder.embed([query])
            # Build a request-local index only from authorized vectors when filtering.
            if len(eligible)==self.snapshot.index.ntotal:
                index = self.snapshot.index
            else:
                matrix = np.ascontiguousarray(np.stack([self.snapshot.index.reconstruct(i) for i in eligible]),dtype=np.float32)
                index = faiss.IndexFlatIP(matrix.shape[1]); index.add(matrix)
            scores, indices = index.search(q,k)
            vector_order = [int(i) for i in indices[0] if i>=0]
            similarity = {int(i):float(s) for s,i in zip(scores[0],indices[0]) if i>=0}
        keyword_order = []
        if mode in {"keyword","hybrid"}:
            scores = bm25(query,texts)
            keyword_order = sorted((i for i in range(len(scores)) if scores[i]>0),key=lambda i:(-scores[i],i))[:k]
        ranks = {}
        for order in (vector_order,keyword_order):
            for rank,i in enumerate(order,1):
                ranks[i] = ranks.get(i,0)+1/(60+rank)
        hits = []
        for i,rrf in ranks.items():
            cov = coverage(query,texts[i])
            # Normalize RRF to [0,1] and use coverage as a transparent second-stage reranker.
            fused = rrf * 61/(2 if mode=="hybrid" else 1)
            score = .65*cov + .35*fused if rerank else fused
            hits.append(Hit(docs[i],score,similarity.get(i,0),cov))
        return sorted(hits,key=lambda h:(-h.score,h.doc.metadata["chunk_id"]))[:top_k]
