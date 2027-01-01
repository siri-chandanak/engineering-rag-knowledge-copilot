import argparse
import json
from dataclasses import replace
from .settings import Settings
from .embeddings import create_embedder
from .store import reindex
from .service import Copilot
from .evaluation import evaluate

def main():
    parser=argparse.ArgumentParser(description="Engineering Knowledge Copilot")
    sub=parser.add_subparsers(dest="command",required=True)
    index=sub.add_parser("index"); index.add_argument("--force",action="store_true")
    ask=sub.add_parser("ask"); ask.add_argument("question");ask.add_argument("--group",action="append",default=[])
    ask.add_argument("--source");ask.add_argument("--section");ask.add_argument("--page",type=int)
    for p in [ask, ev:=sub.add_parser("evaluate")]:
        p.add_argument("--mode",choices=["hybrid","vector","keyword"],default="hybrid")
        p.add_argument("--top-k",type=int)
    ev.add_argument("--dataset",default="eval/questions.json");ev.add_argument("--output",default="eval/results.json")
    server=sub.add_parser("serve");server.add_argument("--host",default="127.0.0.1");server.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    settings=Settings.from_env()
    if args.command=="index":
        result=reindex(settings,create_embedder(settings),args.force)
    elif args.command=="ask":
        filters={k:getattr(args,k) for k in ("source","section","page") if getattr(args,k) is not None}
        result=Copilot(settings).ask(args.question,args.group,filters,args.mode,args.top_k)
    elif args.command=="evaluate":
        result=evaluate(settings,args.dataset,args.output,args.mode,args.top_k)
    else:
        import uvicorn
        uvicorn.run("engineering_copilot.api:app",host=args.host,port=args.port)
        return
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
