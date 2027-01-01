"""Reproducible benchmark matrix. Never overwrites the working index."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from engineering_copilot.settings import Settings
from engineering_copilot.embeddings import create_embedder
from engineering_copilot.store import reindex
from engineering_copilot.evaluation import evaluate

def main():
    base=Settings.from_env()
    results=[]
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp)
        for strategy in ("fixed","recursive","semantic"):
            for size,overlap in [(180,30),(700,100)]:
                settings=replace(base,data=temp/f"{strategy}-{size}",strategy=strategy,chunk_size=size,overlap=overlap)
                stats=reindex(settings,create_embedder(settings))
                for mode,top_k in ([("hybrid",5),("vector",5),("keyword",5),("hybrid",1),("hybrid",3)] if strategy=="recursive" and size==700 else [("hybrid",5)]):
                    result=evaluate(settings,"eval/questions.json",temp/"results.json",mode,top_k)
                    results.append({**result,"chunks":stats["chunks"]})
                    print(strategy,size,mode,top_k,round(result["recall_at_k"],3),round(result["answerable_accuracy"],3),flush=True)
    Path("eval/benchmark.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    main()
