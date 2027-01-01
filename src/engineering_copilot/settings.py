from dataclasses import dataclass
import os
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    corpus: Path = Path("corpus")
    data: Path = Path("data")
    acl: Path = Path("permissions.json")
    embedding: str = "hash"
    embedding_model: str = "nomic-embed-text"
    llm: str = "extractive"
    llm_model: str = "llama3.2"
    ollama_url: str = "http://localhost:11434"
    strategy: str = "recursive"
    chunk_size: int = 700
    overlap: int = 100
    top_k: int = 5
    candidate_k: int = 20
    min_coverage: float = 0.55
    context_budget: int = 2200
    llm_context: int = 4096
    max_output: int = 400

    @classmethod
    def from_env(cls):
        defaults = cls()
        values = {}
        for name in defaults.__dataclass_fields__:
            value = os.getenv("COPILOT_" + name.upper())
            if value is not None:
                values[name] = type(getattr(defaults, name))(value)
        return cls(**values)

    def __post_init__(self):
        if self.embedding not in {"hash", "ollama"} or self.llm not in {"extractive", "ollama"}:
            raise ValueError("Unsupported embedding or generation backend")
        if self.strategy not in {"fixed", "recursive", "semantic"}:
            raise ValueError("Unsupported chunk strategy")
        if not 0 <= self.overlap < self.chunk_size or self.chunk_size < 80:
            raise ValueError("Require 0 <= overlap < chunk_size and chunk_size >= 80")
        if not 1 <= self.top_k <= 50 or self.candidate_k < self.top_k:
            raise ValueError("Require 1 <= top_k <= 50 and candidate_k >= top_k")
        if not 0 <= self.min_coverage <= 1 or self.context_budget < 100 or self.max_output < 1:
            raise ValueError("Invalid evidence coverage or token budget")
        if self.context_budget + self.max_output >= self.llm_context:
            raise ValueError("Reserve context capacity for prompt and question")
