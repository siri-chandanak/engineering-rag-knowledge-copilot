"""Run labeled tests; scores are passage/quote-based, not an LLM judge."""
import json
import statistics
from collections import defaultdict
from pathlib import Path
from .service import Copilot
from .store import Store

def norm(text):
    return " ".join(text.split()).lower()

def evaluate(settings, dataset, output, mode="hybrid", k=None):
    cases = json.loads(Path(dataset).read_text())
    if not cases:
        raise ValueError("Empty evaluation dataset")
    service = Copilot(settings)
    rows=[]
    snapshot=Store(settings.data / "index").load()
    text_by_id={d.metadata["chunk_id"]:d.page_content for d in snapshot.documents}
    for case in cases:
        result = service.ask(case["question"],case.get("groups",[]),case.get("filters"),mode,k)
        expected=case["expected"]
        target=lambda r,e: all(r.get(f)==e.get(f) for f in ("source","section","page"))
        recall = sum(any(target(r,e) and norm(e["evidence"]) in norm(text_by_id[r["chunk_id"]]) for r in result["retrieved"]) for e in expected)/len(expected) if expected else None
        citations=result["citations"]
        # Correctness needs both the labeled passage and the complete labeled evidence.
        correct=sum(any(target(c,e) and norm(e["evidence"]) in norm(c["quote"]) for e in expected) for c in citations)
        grounded=sum(c["quote"] in text_by_id.get(c["chunk_id"],"") and f'{c["quote"]} [{i+1}]' in result["answer"] for i,c in enumerate(citations))
        rows.append({"id":case["id"],"answerable":case["answerable"],"question":case["question"],"result":result,
                     "recall_at_k":recall,"correct_citations":correct,"citation_count":len(citations),
                     "grounded_claims":grounded,"answer_correct":bool(correct) if expected else result["abstained"]})
    positive=[r for r in rows if r["answerable"]]
    negative=[r for r in rows if not r["answerable"]]
    count=sum(r["citation_count"] for r in rows)
    latency=sorted(r["result"]["latency_ms"] for r in rows)
    summary={"questions":len(rows),"answerable":len(positive),"unanswerable":len(negative),
             "mode":mode,"top_k":k or settings.top_k,"strategy":settings.strategy,
             "chunk_size":settings.chunk_size,"overlap":settings.overlap,"embedding":settings.embedding,
             "generation":settings.llm,"recall_at_k":statistics.mean(r["recall_at_k"] for r in positive) if positive else None,
             "citation_correctness":sum(r["correct_citations"] for r in rows)/count if count else None,
             "answer_groundedness_extractive":sum(r["grounded_claims"] for r in rows)/count if count else None,
             "answerable_accuracy":sum(r["answer_correct"] for r in positive)/len(positive) if positive else None,
             "unanswerable_abstention_rate":sum(r["answer_correct"] for r in negative)/len(negative) if negative else None,
             "mean_latency_ms":statistics.mean(latency),"p95_latency_ms":latency[max(0,int(.95*len(latency)+.999)-1)],
             "mean_input_upper_proxy":statistics.mean(r["result"]["tokens"]["estimated_input_upper_proxy"] for r in rows),
             "mean_output_upper_proxy":statistics.mean(r["result"]["tokens"]["estimated_output_upper_proxy"] for r in rows)}
    actual=[r["result"]["tokens"]["actual_model"] for r in rows if r["result"]["tokens"]["actual_model"]]
    summary["llm_calls"]=len(actual)
    summary["mean_actual_input_tokens"]=statistics.mean(t["input"] for t in actual if t["input"] is not None) if any(t["input"] is not None for t in actual) else None
    summary["mean_actual_output_tokens"]=statistics.mean(t["output"] for t in actual if t["output"] is not None) if any(t["output"] is not None for t in actual) else None
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"summary":summary,"details":rows},indent=2)+"\n")
    return summary
