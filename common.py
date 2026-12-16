"""Shared config, DB connection, embeddings and token counting."""
import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")   # no third-party telemetry
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_DIM = 768
ENTITIES = {"JPM": "JPMorgan Chase", "BAC": "Bank of America", "WFC": "Wells Fargo"}


def get_conn():
    import psycopg
    from pgvector.psycopg import register_vector

    # autocommit: a plain SELECT must not leave a transaction open during slow CPU work
    # (Neon kills idle-in-transaction sessions)
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    register_vector(conn)
    return conn


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL, threads=int(os.environ.get("EMBED_THREADS", "2")))


def embed_passages(texts, batch_size=8):
    import numpy as np

    return [np.asarray(v, dtype="float32") for v in _embedder().embed(list(texts), batch_size=batch_size)]


def embed_query(text):
    import numpy as np

    return np.asarray(next(iter(_embedder().query_embed([text]))), dtype="float32")


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(EMBED_MODEL)
    tok.no_truncation()   # bge ships max_length=512 truncation; we need true counts
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def token_offsets(text: str):
    return _tokenizer().encode(text, add_special_tokens=False).offsets


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()
