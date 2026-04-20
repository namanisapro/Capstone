from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)

# Enable LangSmith tracing if configured
if os.getenv("LANGCHAIN_TRACING_V2") == "true":
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", os.getenv("LANGCHAIN_ENDPOINT", ""))
    os.environ.setdefault("LANGCHAIN_API_KEY", os.getenv("LANGCHAIN_API_KEY", ""))
    os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "ShopSense_AI"))
    print(f"[LangSmith] Tracing enabled → project: {os.getenv('LANGCHAIN_PROJECT')}")


class Settings:
    # NVIDIA LLM (kept for RAG pipeline compatibility)
    NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "").strip()
    NVIDIA_MODEL: str = os.getenv("NVIDIA_MODEL", "").strip() or "meta/llama-3.3-70b-instruct"

    # Groq LLM (used for multi-agent graph — higher rate limits)
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "").strip() or "meta-llama/llama-4-scout-17b-16e-instruct"

    # SQLite — structured data (products + reviews)
    SQLITE_DB_PATH: str = str(BASE_DIR / "data" / "shopsense_ai.db")

    # ChromaDB — unstructured data (embeddings)
    CHROMA_STORE_PATH: str = str(BASE_DIR / "data" / "chroma_store")

    # Source CSV
    CSV_PATH: str = str(BASE_DIR / "data" / "processed" / "merged_data1.csv")

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.SQLITE_DB_PATH}"


settings = Settings()