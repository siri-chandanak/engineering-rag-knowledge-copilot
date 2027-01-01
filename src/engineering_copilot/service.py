from .embeddings import create_embedder
from .store import Store, signature
from .retrieval import Retriever
from .generation import answer_question

class Copilot:
    def __init__(self,settings):
        self.settings = settings
        self.embedder = create_embedder(settings)
    def ask(self,question,groups=(),filters=None,mode="hybrid",top_k=None):
        if not isinstance(question,str) or not question.strip() or len(question)>1000:
            raise ValueError("Question must contain 1–1000 characters")
        snapshot = Store(self.settings.data / "index").load()
        if snapshot is None:
            raise ValueError("Index missing; run the index command first")
        if snapshot.signature != signature(self.settings,self.embedder):
            raise ValueError("Index configuration changed; reindex before querying")
        retriever = Retriever(snapshot,self.embedder,self.settings.candidate_k)
        return answer_question(question.strip(),retriever,self.settings,groups,filters,mode,top_k)
