"""Read-only query API; the server, not the caller, assigns access groups."""
import json
import os
import secrets
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ConfigDict
import httpx
from .settings import Settings
from .service import Copilot

app=FastAPI(title="Engineering Knowledge Copilot",version="0.1.0")
class Filters(BaseModel):
    model_config=ConfigDict(extra="forbid")
    source: str|None=None
    section: str|None=None
    page: int|None=None
    document_id: str|None=None
class Question(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question: str=Field(min_length=1,max_length=1000)
    mode: Literal["hybrid","keyword","vector"]="hybrid"
    top_k: int|None=Field(default=None,ge=1,le=50)
    filters: Filters=Field(default_factory=Filters)

def groups_from_auth(authorization):
    if not authorization:
        return []
    if not authorization.startswith("Bearer "):
        raise HTTPException(401,"Invalid authorization")
    token=authorization[7:]
    try:
        mapping=json.loads(os.getenv("COPILOT_API_TOKENS","{}"))
        if not isinstance(mapping,dict) or any(not isinstance(g,list) or any(not isinstance(x,str) for x in g) for g in mapping.values()):
            raise ValueError("Invalid token configuration")
    except (ValueError,TypeError):
        raise HTTPException(503,"Authentication configuration unavailable")
    for key,groups in mapping.items():
        if key and secrets.compare_digest(token.encode(),key.encode()):
            return groups
    raise HTTPException(401,"Invalid authorization")

@app.get("/",response_class=HTMLResponse)
def home():
    return HTMLResponse(Path(__file__).with_name("web.html").read_text(encoding="utf-8"))

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/v1/ask")
def ask(request:Question,authorization:str|None=Header(default=None)):
    groups=groups_from_auth(authorization)
    try:
        return Copilot(Settings.from_env()).ask(request.question,groups,request.filters.model_dump(exclude_none=True),request.mode,request.top_k)
    except (ValueError,FileNotFoundError) as exc:
        raise HTTPException(400,str(exc))
    except (httpx.HTTPError,OSError):
        raise HTTPException(503,"Knowledge service temporarily unavailable")
