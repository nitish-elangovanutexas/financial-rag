"""FastAPI service.   uvicorn app:app --port 8000

POST /query  {"question": "...", "filters": {"entity": "JPM", "source_type": "10-K"}, "use_cache": true}
Per-stage OpenTelemetry spans (cache_lookup, retrieval, analysis, critique) go to data/traces.jsonl.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from telemetry import setup_tracing

setup_tracing()

from agents import Pipeline  # noqa: E402  (after tracing is configured)
from cache import SemanticCache  # noqa: E402


class QueryIn(BaseModel):
    question: str = Field(min_length=3)
    filters: dict = Field(default_factory=dict)
    use_cache: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = await Pipeline(cache=SemanticCache()).start()
    yield
    await app.state.pipeline.close()


app = FastAPI(title="financial-rag", lifespan=lifespan)


@app.get("/health")
async def health():
    p = app.state.pipeline
    return {"status": "ok", "cache_entries": len(p.cache), "cache_hits": p.cache.hits, "cache_misses": p.cache.misses}


@app.post("/query")
async def query(body: QueryIn):
    return await app.state.pipeline.answer(body.question, body.filters, use_cache=body.use_cache)
