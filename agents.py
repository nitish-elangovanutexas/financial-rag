"""Multi-agent pipeline.

Google ADK orchestrates:  Retrieval -> Financial Analysis -> Critique (CrewAI), max 1 retry.
  * Retrieval  : ADK agent, deterministic (no LLM); calls the MCP tool retrieve_chunks.
  * Analysis   : ADK LlmAgent (Gemini); calls the MCP tool calculate_metric; cites chunk_ids.
  * Critique   : CrewAI agent (Gemini) after a deterministic citation check.
"""
import asyncio
import contextvars
import json
import os
import re
import time
import uuid
from contextlib import AsyncExitStack
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from opentelemetry import trace

import common  # noqa: F401  (loads .env)
from cache import SemanticCache
from ratelimit import LLM_LIMITER
from scope import extract_entity, extract_period

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(ROOT, ".venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(ROOT, ".venv", "bin", "python")
if not os.path.exists(PYTHON):
    import sys
    PYTHON = sys.executable
MCP_PARAMS = StdioServerParameters(command=PYTHON, args=[os.path.join(ROOT, "mcp_server.py")], cwd=ROOT)
CALC_PARAMS = StdioServerParameters(command=PYTHON, args=[*MCP_PARAMS.args, "--no-warmup"], cwd=ROOT)
tracer = trace.get_tracer("financial_rag")
CHUNK_ID_RE = re.compile(r"[\w.\-]+:(?:structure|fixed|all):\d+")

# per-request scratch shared between the orchestrator and the stage agents
REQ: contextvars.ContextVar[dict] = contextvars.ContextVar("req")


class Stage:
    """Per-stage OpenTelemetry span + wall-clock timing recorded into the request scratch."""

    def __init__(self, name, **attrs):
        self.name, self.attrs = name, attrs

    def __enter__(self):
        self.span = tracer.start_span(f"stage.{self.name}", attributes=self.attrs)
        self.t0 = time.perf_counter()
        return self.span

    def __exit__(self, et, ev, tb):
        ms = (time.perf_counter() - self.t0) * 1000
        timings = REQ.get()["timings_ms"]
        timings[self.name] = timings.get(self.name, 0.0) + ms
        self.span.set_attribute("duration_ms", ms)
        if ev:
            self.span.record_exception(ev)
        self.span.end()


def _text(event) -> str:
    return "".join(p.text or "" for p in (event.content.parts if event.content and event.content.parts else []) if getattr(p, "text", None))


# ----------------------------------------------------------------------------- agents
class RetrievalAgent(BaseAgent):
    model_config = {"arbitrary_types_allowed": True}
    mcp_session: Any = None
    chunk_mode: str = "structure"
    top_k: int = 5

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        req = REQ.get()
        q, filters = req["question"], req["filters"]
        args = {"query": q, "chunk_mode": self.chunk_mode, "top_k": self.top_k}
        entity = filters.get("entity") or extract_entity(q)
        period = filters.get("period") or extract_period(q)
        if entity:
            args["entity"] = entity
        if filters.get("source_type"):
            args["source_type"] = filters["source_type"]
        if period and re.fullmatch(r"20\d\d", str(period)):
            args["fiscal_year"] = int(period)
        with Stage("retrieval", entity=entity or "", period=str(period or "")) as span:
            chunks = await self._call(args)
            if not chunks and "fiscal_year" in args:       # period guess too strict -> relax once
                args.pop("fiscal_year")
                chunks = await self._call(args)
            span.set_attribute("chunks", len(chunks))
        req["chunks"], req["retrieval_args"] = chunks, args
        req["tool_calls"].append({"tool": "retrieve_chunks", "args": args, "n_results": len(chunks)})
        yield Event(author=self.name, invocation_id=ctx.invocation_id,
                    content=types.Content(role="model", parts=[types.Part(text=f"retrieved {len(chunks)} chunks")]))

    async def _call(self, args):
        res = await self.mcp_session.call_tool("retrieve_chunks", args)
        if res.isError:
            raise RuntimeError("retrieve_chunks failed: " + _text_of(res))
        sc = res.structuredContent
        if sc and "result" in sc:
            return sc["result"]
        return [json.loads(c.text) for c in res.content if getattr(c, "text", None)]


def _text_of(res):
    return " ".join(getattr(c, "text", "") for c in res.content)


def format_chunks(chunks, limit_chars=2600):
    out = []
    for c in chunks:
        body = c["content"] if len(c["content"]) <= limit_chars else c["content"][:limit_chars] + " ..."
        out.append(f"[{c['chunk_id']}] ({c['entity']}, {c['source_type']}, {c['filing_date']}, section: {c['section_title']})\n{body}")
    return "\n\n".join(out)


def analysis_instruction(_ctx) -> str:
    req = REQ.get()
    fb = ""
    if req.get("feedback"):
        fb = "\n\nA reviewer rejected your previous answer. Fix these issues:\n- " + "\n- ".join(req["feedback"])
    return (
        "You are a financial analyst. Answer the question using ONLY the retrieved chunks below.\n"
        "Rules:\n"
        "1. Cite every factual claim with the chunk_id in square brackets, exactly as written, e.g. [JPM-10K-...:structure:12].\n"
        "2. Any arithmetic (percent change, ratio, sum, mean) MUST be done by calling the calculate_metric tool; never compute by hand. "
        "State the inputs and the tool result.\n"
        "3. If the chunks do not contain the answer, say so plainly and cite nothing you cannot support.\n"
        "4. Be concise (under 150 words). Complaint records contain structured fields only, no narratives.\n\n"
        f"Question: {req['question']}\n\nRetrieved chunks:\n{format_chunks(req['chunks'])}{fb}"
    )


async def _before_model(callback_context, llm_request):
    await LLM_LIMITER.acquire_async()
    req = REQ.get()
    req["llm_calls"] += 1
    return None


def build_analysis_agent(toolset):
    return LlmAgent(
        name="financial_analysis",
        model=Gemini(model=MODEL, retry_options=types.HttpRetryOptions(attempts=5, initial_delay=4.0, max_delay=60.0,
                                                                       http_status_codes=[429, 500, 503])),
        instruction=analysis_instruction,
        tools=[toolset],
        before_model_callback=_before_model,
        generate_content_config=types.GenerateContentConfig(temperature=0.0),
    )


def critique_sync(question, chunks, answer, citations):
    """CrewAI critic. Returns (verdict, issues, usage)."""
    from crewai import LLM, Agent, Crew, Task

    llm = LLM(model=f"gemini/{MODEL}", api_key=os.environ["GEMINI_API_KEY"], temperature=0.0)
    critic = Agent(
        role="Financial answer critic",
        goal="Reject answers whose claims or numbers are not supported by the cited chunks",
        backstory="A meticulous reviewer of bank filings who checks each claim against its cited source text.",
        llm=llm, allow_delegation=False, verbose=False,
    )
    cited = [c for c in chunks if c["chunk_id"] in citations]
    task = Task(
        description=(
            f"Question: {question}\n\nAnswer under review:\n{answer}\n\nCited source chunks:\n{format_chunks(cited or chunks, 1800)}\n\n"
            "Check that (1) every claim and number in the answer is supported by a cited chunk, (2) the answer addresses the question, "
            "(3) saying the evidence is insufficient is acceptable when true. Respond with ONLY a JSON object: "
            '{"verdict": "pass" or "fail", "issues": ["short issue", ...]}'
        ),
        expected_output='JSON: {"verdict": "pass"|"fail", "issues": [...]}',
        agent=critic,
    )
    crew = Crew(agents=[critic], tasks=[task], verbose=False)
    LLM_LIMITER.acquire()
    out = crew.kickoff()
    raw = str(getattr(out, "raw", out))
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    verdict = "pass" if str(data.get("verdict", "")).lower() == "pass" else "fail"
    issues = [str(i) for i in data.get("issues", [])] or ([] if verdict == "pass" else ["critic output unparseable: " + raw[:120]])
    um = getattr(crew, "usage_metrics", None)
    usage = {"in": getattr(um, "prompt_tokens", 0) or 0, "out": getattr(um, "completion_tokens", 0) or 0}
    return verdict, issues, usage


class Orchestrator(BaseAgent):
    """ADK orchestrator: retrieval -> analysis -> critique, one retry on critique failure."""
    model_config = {"arbitrary_types_allowed": True}
    retrieval: Any = None
    analysis: Any = None

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        req = REQ.get()
        async for ev in self.retrieval.run_async(ctx):
            yield ev
        valid_ids = {c["chunk_id"] for c in req["chunks"]}
        for attempt in (0, 1):
            answer = ""
            with Stage("analysis", attempt=attempt):
                async for ev in self.analysis.run_async(ctx):
                    if ev.usage_metadata:
                        req["tokens"]["in"] += ev.usage_metadata.prompt_token_count or 0
                        req["tokens"]["out"] += (ev.usage_metadata.candidates_token_count or 0) + (ev.usage_metadata.thoughts_token_count or 0)
                    for fc in ev.get_function_calls():
                        req["tool_calls"].append({"tool": fc.name, "args": dict(fc.args or {})})
                    for fr in ev.get_function_responses():
                        req["tool_calls"][-1]["response"] = fr.response
                    if ev.is_final_response():
                        answer = _text(ev) or answer
                    yield ev
            citations = sorted(set(CHUNK_ID_RE.findall(answer)))
            bad = [c for c in citations if c not in valid_ids]
            with Stage("critique", attempt=attempt) as span:
                if not answer.strip():
                    verdict, issues = "fail", ["empty answer"]
                elif bad:
                    verdict, issues = "fail", [f"cites chunk_ids that were not retrieved: {bad}"]
                elif not citations and not re.search(r"\b(not|no|insufficient|cannot)\b", answer, re.I):
                    verdict, issues = "fail", ["answer has no chunk_id citations"]
                else:
                    verdict, issues, usage = await asyncio.to_thread(critique_sync, req["question"], req["chunks"], answer, set(citations))
                    req["tokens"]["in"] += usage["in"]; req["tokens"]["out"] += usage["out"]
                    req["llm_calls"] += 1
                span.set_attribute("verdict", verdict)
            req.update(answer=answer, citations=citations, critique={"verdict": verdict, "issues": issues, "attempts": attempt + 1})
            yield Event(author=self.name, invocation_id=ctx.invocation_id,
                        content=types.Content(role="model", parts=[types.Part(text=f"critique[{attempt}]: {verdict}")]))
            if verdict == "pass":
                return
            req["feedback"] = issues


# ----------------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cache: SemanticCache | None = None, chunk_mode: str = "structure", top_k: int = 5):
        self.cache, self.chunk_mode, self.top_k = cache, chunk_mode, top_k
        self._stack: AsyncExitStack | None = None

    async def start(self):
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(MCP_PARAMS))
        mcp_session = await self._stack.enter_async_context(ClientSession(read, write))
        await mcp_session.initialize()
        self.toolset = McpToolset(connection_params=StdioConnectionParams(server_params=CALC_PARAMS, timeout=60),
                                  tool_filter=["calculate_metric"])
        self._stack.push_async_callback(self.toolset.close)
        self.retrieval = RetrievalAgent(name="retrieval", mcp_session=mcp_session, chunk_mode=self.chunk_mode, top_k=self.top_k)
        self.analysis = build_analysis_agent(self.toolset)
        self.orchestrator = Orchestrator(name="orchestrator", retrieval=self.retrieval, analysis=self.analysis,
                                         sub_agents=[self.retrieval, self.analysis])
        self.sessions = InMemorySessionService()
        self.runner = Runner(app_name="financial_rag", agent=self.orchestrator, session_service=self.sessions)
        return self

    async def close(self):
        if self._stack:
            await self._stack.aclose()

    async def answer(self, question: str, filters: dict | None = None, use_cache: bool = True) -> dict:
        filters = filters or {}
        req = {"question": question, "filters": filters, "timings_ms": {}, "tool_calls": [], "tokens": {"in": 0, "out": 0},
               "llm_calls": 0, "feedback": None, "chunks": []}
        token = REQ.set(req)
        t0 = time.perf_counter()
        try:
            with tracer.start_as_current_span("pipeline.answer", attributes={"question.len": len(question)}) as root:
                vec = None
                if self.cache is not None and use_cache:
                    with Stage("cache_lookup") as span:
                        vec = self.cache._vec(question)
                        hit, sim = self.cache.get(question, filters, vec=vec)
                        span.set_attribute("hit", hit is not None)
                    if hit is not None:
                        root.set_attribute("cache_hit", True)
                        return {**hit, "cache_hit": True, "cache_similarity": sim, "timings_ms": dict(req["timings_ms"]),
                                "latency_ms": (time.perf_counter() - t0) * 1000, "tokens": {"in": 0, "out": 0}, "llm_calls": 0}
                sid = uuid.uuid4().hex
                await self.sessions.create_session(app_name="financial_rag", user_id="u", session_id=sid)
                msg = types.Content(role="user", parts=[types.Part(text=question)])
                async for _ in self.runner.run_async(user_id="u", session_id=sid, new_message=msg):
                    pass
                result = {
                    "question": question, "answer": req.get("answer", ""), "citations": req.get("citations", []),
                    "critique": req.get("critique"), "tool_calls": req["tool_calls"],
                    "chunks": [{k: c[k] for k in ("chunk_id", "entity", "source_type", "filing_date", "section_title", "score")}
                               for c in req["chunks"]],
                    "chunk_mode": self.chunk_mode,
                }
                if self.cache is not None and use_cache and req.get("critique", {}).get("verdict") == "pass":
                    self.cache.put(question, result, filters, vec=vec)    # only verified answers are cached
                root.set_attribute("verdict", (req.get("critique") or {}).get("verdict", "none"))
                return {**result, "cache_hit": False, "timings_ms": dict(req["timings_ms"]),
                        "latency_ms": (time.perf_counter() - t0) * 1000, "tokens": dict(req["tokens"]), "llm_calls": req["llm_calls"]}
        finally:
            REQ.reset(token)
