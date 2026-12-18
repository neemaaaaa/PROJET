"""Configuration commune au CLI et à Streamlit. Les secrets ne sont pas dans Git."""
import os
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
E5_MODEL = "intfloat/multilingual-e5-small"
DIM = 384

@dataclass(frozen=True)
class Settings:
    mode: str = "local"
    collection: str = "prusa_v1_local"   # collection Qdrant (local) ou index Pinecone (cloud)
    pinecone_key: str = ""
    groq_key: str = ""
    model: str = "openai/gpt-oss-20b"
    router_model: str = "qwen/qwen3.8-27b"   # autre modèle = autre quota Groq gratuit
    local_path: Path = ROOT / ".index"
    corpus: Path = ROOT / "data" / "corpus"

    @classmethod
    def load(cls):
        from dotenv import load_dotenv
        # Priorité : variables déjà définies (terminal, Secrets Streamlit), puis .env.cloud, puis .env.
        # load_dotenv n'écrase jamais une variable existante, d'où l'ordre de lecture.
        load_dotenv(ROOT / ".env.cloud")
        load_dotenv(ROOT / ".env")
        mode = os.getenv("RAG_MODE", "local")
        if mode not in ("local", "cloud"):
            raise ValueError("RAG_MODE doit être local ou cloud")
        return cls(mode=mode,
                   collection=os.getenv("PINECONE_INDEX", "prusa-v1") if mode == "cloud" else "prusa_v1_local",
                   pinecone_key=os.getenv("PINECONE_API_KEY", ""),
                   groq_key=os.getenv("GROQ_API_KEY", ""),
                   model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                   router_model=os.getenv("ROUTER_MODEL", "qwen/qwen3.8-27b"))
