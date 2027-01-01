"""Evidence-only answers: quotations must exist verbatim in authorized chunks."""
import json
import re
import time
import httpx
from .embeddings import terms
from .retrieval import coverage
from .prompts import build_prompt

ABSTAIN = "I don't have enough evidence in the accessible documentation to answer this question."

def estimate_tokens(text):
    # Conservative UTF-8 byte count upper-bound proxy; actual model counts reported separately.
    return len(text.encode("utf-8"))

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+",text) if s.strip()]

def constraints_supported(question, text):
    """Reject mismatched explicit bounds/units and unsupported trailing scope.
    
    Not semantic entailment: deliberately conservative for the offline baseline.
    """
    q, t = set(terms(question)), set(terms(text))
    categories = [
        ({"minimum","min","lowest"}, {"minimum","min","lowest","least"}),
        ({"maximum","max","highest"}, {"maximum","max","highest","limit","upper"}),
        ({"dollar","dollars","usd"}, {"dollar","dollars","usd"}),
        ({"password","passwords"}, {"password","passwords"}),
        ({"cipher","ciphers"}, {"cipher","ciphers"}),
        ({"ip","ipv4","ipv6"}, {"ip","ipv4","ipv6"}),
    ]
    for triggers, evidence in categories:
        if triggers & q and not (evidence & t):
            return False
    # Scope following "for" is often a required entity or environment.
    for match in re.finditer(r"\bfor ([^?.,;]+)", question.lower()):
        scope = set(terms(match.group(1)))
        if len(scope) >= 2 and not scope & t:
            return False
    return True

def extract_evidence(question,hits,threshold):
    ranked = []
    for hit in hits:
        section = hit.doc.metadata["section"]
        for sent in sentences(hit.doc.page_content):
            if not constraints_supported(question,section+" "+sent):
                continue
            cov = coverage(question,section+" "+sent)
            direct = coverage(question,sent)
            ranked.append((cov,direct,hit.score,sent,hit.doc.metadata["chunk_id"]))
    if not ranked:
        return []
    best = max(ranked,key=lambda x:(x[0],x[1],x[2]))
    if best[0] < threshold or best[1] < threshold * .55 or not set(terms(question)) & set(terms(best[3])):
        return []
    return [{"quote":best[3],"chunk_id":best[4]}]

def select_context(question,hits,budget):
    selected = []
    if estimate_tokens(build_prompt(question, [])) > budget:
        return selected
    for hit in hits:
        if estimate_tokens(build_prompt(question,selected+[hit])) <= budget:
            selected.append(hit)
    return selected

def validate_evidence(items,hits,question,threshold):
    if not isinstance(items,list):
        return []
    allowed = {h.doc.metadata["chunk_id"]:h.doc for h in hits}
    output,seen = [],set()
    for item in items[:3]:
        if not isinstance(item,dict):
            continue
        quote, cid = item.get("quote"),item.get("chunk_id")
        if not isinstance(cid,str) or not isinstance(quote,str) or cid not in allowed:
            continue
        quote = quote.strip()
        d = allowed[cid]
        if not quote or quote not in d.page_content or (cid,quote) in seen:
            continue
        if not constraints_supported(question,d.metadata["section"]+" "+quote):
            continue
        if coverage(question,d.metadata["section"]+" "+quote) < threshold or coverage(question,quote) < threshold*.55:
            continue
        seen.add((cid,quote))
        output.append({"chunk_id":cid,"quote":quote,"source":d.metadata["source"],"section":d.metadata["section"],"page":d.metadata["page"],"document_id":d.metadata["document_id"]})
    return output

def answer_question(question,retriever,settings,groups=(),filters=None,mode="hybrid",top_k=None):
    start = time.perf_counter()
    hits = retriever.search(question,groups,filters,top_k or settings.top_k,mode)
    retrieved_at = time.perf_counter()
    selected = select_context(question,hits,settings.context_budget)
    prompt = build_prompt(question,selected)
    actual = None
    estimated = estimate_tokens(prompt)
    eligible = extract_evidence(question,selected,settings.min_coverage)
    items = []
    if eligible or (settings.llm == "ollama" and selected):
        if settings.llm == "ollama":
            response = httpx.post(settings.ollama_url.rstrip("/")+"/api/generate",json={
                "model":settings.llm_model,"prompt":prompt,"format":"json","stream":False,
                "options":{"temperature":0,"num_ctx":settings.llm_context,"num_predict":settings.max_output}
            },timeout=120,trust_env=False)
            response.raise_for_status()
            data = response.json()
            actual = {"input":data.get("prompt_eval_count"),"output":data.get("eval_count")}
            try:
                parsed = json.loads(data["response"])
                items = parsed.get("evidence",[]) if isinstance(parsed,dict) else []
            except (KeyError,ValueError,TypeError):
                items = []
        else:
            items = eligible
    citations = validate_evidence(items,selected,question,0.15 if settings.llm == "ollama" else settings.min_coverage)
    answer = "\n".join(f'{c["quote"]} [{i+1}]' for i,c in enumerate(citations)) if citations else ABSTAIN
    return {"answer":answer,"abstained":not citations,"citations":citations,
            "retrieved":[{"chunk_id":h.doc.metadata["chunk_id"],"source":h.doc.metadata["source"],"section":h.doc.metadata["section"],"page":h.doc.metadata["page"],"score":round(h.score,5)} for h in hits],
            "latency_ms":round((time.perf_counter()-start)*1000,3),"retrieval_ms":round((retrieved_at-start)*1000,3),
            "tokens":{"estimated_input_upper_proxy":estimated,"estimated_output_upper_proxy":estimate_tokens(answer),"actual_model":actual},
            "generation_backend":settings.llm,"index_generation":retriever.snapshot.generation}
