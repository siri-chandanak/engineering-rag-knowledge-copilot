import json
from dataclasses import replace
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from engineering_copilot.settings import Settings
from engineering_copilot.embeddings import create_embedder, HashEmbedder
from engineering_copilot.loaders import load_document
from engineering_copilot.chunking import chunk_documents
from engineering_copilot.store import Store, reindex
from engineering_copilot.service import Copilot
from engineering_copilot.api import app
from engineering_copilot.retrieval import Hit
from engineering_copilot.generation import validate_evidence, select_context

@pytest.fixture
def fixture(tmp_path):
    corpus=tmp_path/"corpus";corpus.mkdir()
    acl=tmp_path/"acl.json"
    (corpus/"public.md").write_text("## Kafka lag\nKafka consumer lag requires inspecting group offsets.")
    (corpus/"private.txt").write_text("## Ledger\nInternal ledger recovery target is forty-five minutes.")
    (corpus/"unlisted.txt").write_text("Unlisted confidential recovery instructions.")
    acl.write_text(json.dumps({"public.md":["public"],"private.txt":["sre"]}))
    s=Settings(corpus=corpus,data=tmp_path/"data",acl=acl,chunk_size=300,overlap=30)
    return s

def test_load_formats():
    root=Path("corpus")
    for name in ("kubernetes.md","network.pdf","kafka.html","database.txt"):
        docs=load_document(root/name,name,["public"])
        assert docs and all(isinstance(d,Document) for d in docs)
        assert all(d.metadata["document_id"] and d.metadata["source"]==name for d in docs)
        if name.endswith(".pdf"):
            assert [d.metadata["page"] for d in docs]==[1,2,3,4]
        if name.endswith(".html"):
            assert all("Navigation only" not in d.page_content for d in docs)

@pytest.mark.parametrize("strategy",["fixed","recursive","semantic"])
def test_chunks(fixture,strategy):
    doc=Document(page_content=("Kafka events need reliable delivery. "*20)+"PostgreSQL recovery requires backups. "*20,
                 metadata={"document_id":"x","source":"a","section":"Test","page":None,"permissions":["public"]})
    embed=create_embedder(fixture)
    chunks=chunk_documents([doc],strategy,100,20,embed)
    assert len(chunks)>1 and all(0<len(c.page_content)<=100 for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks})==len(chunks)
    assert all(c.page_content in doc.page_content for c in chunks)

def test_embedding_cache(fixture):
    e=create_embedder(fixture); a=e.embed(["same text"])
    e2=create_embedder(fixture); b=e2.embed(["same text"])
    assert e2.hits==1 and e2.misses==0
    assert (a==b).all() and a.shape==(1,1024)

def test_persistence_updates_deletes(fixture):
    e=create_embedder(fixture); first=reindex(fixture,e)
    second=reindex(fixture,create_embedder(fixture))
    assert first["generation"]==second["generation"] and second["changed"]==0
    (fixture.corpus/"public.md").write_text("## Kafka lag\nKafka consumer lag requires inspecting network throughput.")
    third=reindex(fixture,create_embedder(fixture))
    assert third["changed"]==1 and third["reused_chunks"]==2
    (fixture.corpus/"private.txt").unlink()
    fourth=reindex(fixture,create_embedder(fixture))
    assert fourth["deleted"]==1
    assert all(d.metadata["source"]!="private.txt" for d in Store(fixture.data/"index").load().documents)

def test_acl_revocation(fixture):
    reindex(fixture,create_embedder(fixture))
    service=Copilot(fixture)
    assert not service.ask("What is the internal ledger recovery target?",["sre"])["abstained"]
    fixture.acl.write_text(json.dumps({"public.md":["public"],"private.txt":[]}))
    reindex(fixture,create_embedder(fixture))
    assert service.ask("What is the internal ledger recovery target?",["sre"])["abstained"]

@pytest.mark.parametrize("mode",["hybrid","vector","keyword"])
def test_permission_filter_abstention(fixture,mode):
    reindex(fixture,create_embedder(fixture))
    service=Copilot(fixture)
    result=service.ask("What requires inspecting group offsets for Kafka consumer lag?",mode=mode)
    assert not result["abstained"] and result["citations"][0]["source"]=="public.md"
    denied=service.ask("What is the internal ledger recovery target?",filters={"source":"private.txt"},mode=mode)
    assert denied["abstained"] and denied["retrieved"]==[]
    assert service.ask("Unlisted confidential recovery instructions?",groups=["sre"],mode=mode)["abstained"]
    assert service.ask("What is the Elasticsearch shard count?",mode=mode)["abstained"]

def test_mismatched_embedding_config(fixture):
    reindex(fixture,create_embedder(fixture))
    with pytest.raises(ValueError,match="configuration changed"):
        Copilot(replace(fixture,chunk_size=500)).ask("Kafka lag")

def test_validate_quote_and_budget():
    doc=Document(page_content="Kafka consumer lag requires inspecting group offsets.",metadata={"source":"kafka","section":"lag","page":None,"document_id":"d","chunk_id":"c"})
    hit=Hit(doc,1,1,1)
    assert validate_evidence([{"chunk_id":"c","quote":"fabricated"}],[hit],"Kafka lag",.5)==[]
    assert validate_evidence([{"chunk_id":"not-allowed","quote":doc.page_content}],[hit],"Kafka lag",.5)==[]
    assert validate_evidence([{"chunk_id":"c","quote":doc.page_content}],[hit],"Kafka lag",.5)
    assert select_context("Kafka lag",[hit],10)==[]

def test_api_role_cannot_be_self_assigned(fixture,monkeypatch):
    reindex(fixture,create_embedder(fixture))
    for name in ("corpus","data","acl","chunk_size","overlap"):
        monkeypatch.setenv("COPILOT_"+name.upper(),str(getattr(fixture,name)))
    monkeypatch.setenv("COPILOT_API_TOKENS",json.dumps({"test-token":["sre"]}))
    client=TestClient(app)
    q={"question":"What is the internal ledger recovery target?","filters":{"source":"private.txt"}}
    assert client.post("/v1/ask",json={**q,"groups":["sre"]}).status_code==422
    assert client.post("/v1/ask",json=q).json()["abstained"]
    assert client.post("/v1/ask",json=q,headers={"Authorization":"Bearer wrong"}).status_code==401
    assert not client.post("/v1/ask",json=q,headers={"Authorization":"Bearer test-token"}).json()["abstained"]
    assert client.get("/").status_code==200

def test_ollama_contract_with_mock(fixture,monkeypatch):
    import engineering_copilot.generation as gen
    reindex(fixture,create_embedder(fixture))
    doc=next(d for d in Store(fixture.data/"index").load().documents if d.metadata["source"]=="public.md")
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {"response":json.dumps({"evidence":[{"chunk_id":doc.metadata["chunk_id"],"quote":doc.page_content}]}),"prompt_eval_count":123,"eval_count":45}
    def mock_post(url,**kwargs):
        assert url.endswith("/api/generate") and kwargs["json"]["format"]=="json"
        return Response()
    monkeypatch.setattr(gen.httpx,"post",mock_post)
    result=Copilot(replace(fixture,llm="ollama")).ask("What should I inspect for Kafka consumer lag?")
    assert not result["abstained"] and result["tokens"]["actual_model"]=={"input":123,"output":45}
