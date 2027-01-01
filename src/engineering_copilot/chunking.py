import re
from langchain_core.documents import Document
from .loaders import digest

def _windows(text, size, overlap, recursive):
    start = 0
    while start < len(text):
        end = min(start+size, len(text))
        if recursive and end < len(text):
            for separator in ("\n\n", "\n", ". ", " "):
                split = text.rfind(separator, start+max(size//2, overlap+1), end)
                if split >= 0:
                    end = split + len(separator)
                    break
        yield start, end
        if end == len(text):
            break
        start = max(start+1, end-overlap)

def _semantic(text, size, overlap, embedder):
    # Detect topic transitions using adjacent sentence embeddings; bound long groups.
    spans = [m.span() for m in re.finditer(r"[^.!?\n]+(?:[.!?]+(?=\s|$)|$|\n|[.!?]+)", text)]
    if len(spans) < 2:
        yield from _windows(text, size, overlap, True)
        return
    # Use exact character ranges including punctuation/whitespace.
    starts = [0] + [a for a,_ in spans[1:]]
    ends = starts[1:] + [len(text)]
    vectors = embedder.embed([text[a:b] for a,b in zip(starts,ends)])
    group_start = 0
    boundaries = []
    for i in range(1,len(starts)):
        sim = float(vectors[i-1] @ vectors[i])
        if (sim < 0.25 and starts[i]-group_start >= size//2) or ends[i]-group_start > size:
            boundaries.append((group_start, starts[i]))
            group_start = starts[i]
    boundaries.append((group_start, len(text)))
    for a,b in boundaries:
        a = max(0, a-overlap) if a else 0
        for x,y in _windows(text[a:b],size,overlap,True):
            yield a+x,a+y

def chunk_documents(documents, strategy, size, overlap, embedder):
    result = []
    for doc in documents:
        text = doc.page_content
        windows = _semantic(text,size,overlap,embedder) if strategy == "semantic" else _windows(text,size,overlap,strategy=="recursive")
        seen = set()
        for start,end in windows:
            content = text[start:end].strip()
            if not content or content in seen:
                continue
            seen.add(content)
            m = dict(doc.metadata)
            m.update(start=start, end=end, strategy=strategy)
            m["chunk_id"] = digest(f'{m["document_id"]}:{m["section"]}:{m["page"]}:{start}:{end}:{content}')[:32]
            result.append(Document(page_content=content, metadata=m))
    # Repeated identical section labels/content may produce the same ID.
    return list({d.metadata["chunk_id"]: d for d in result}.values())
