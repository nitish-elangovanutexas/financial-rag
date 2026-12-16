"""MCP server (stdio) exposing retrieve_chunks and calculate_metric.

    python mcp_server.py
"""
import sys

from mcp.server.fastmcp import FastMCP

from metrics import calculate_metric as _calc
from retrieval import retrieve

mcp = FastMCP("financial-rag")


@mcp.tool()
def retrieve_chunks(query: str, entity: str | None = None, source_type: str | None = None,
                    fiscal_year: int | None = None, date_from: str | None = None, date_to: str | None = None,
                    chunk_mode: str = "structure", top_k: int = 5) -> list[dict]:
    """Semantic search over CFPB complaints and 10-K filings (JPM, BAC, WFC).

    Filters: entity (JPM|BAC|WFC), source_type ('10-K' | 'cfpb_complaint'), fiscal_year,
    date_from/date_to (YYYY-MM-DD, on filing/received date), chunk_mode ('structure'|'fixed').
    Returns chunks with chunk_id, section_title, content and cosine score."""
    return retrieve(query, entity=entity, source_type=source_type, fiscal_year=fiscal_year, date_from=date_from,
                    date_to=date_to, chunk_mode=chunk_mode, top_k=max(1, min(int(top_k), 20)))


@mcp.tool()
def calculate_metric(metric: str, values: list[str]) -> dict:
    """Exact arithmetic. metric: pct_change (values=[old, new] -> % change), ratio (values=[numerator,
    denominator]), sum, mean. Values may be numbers or strings like '$1,234', '(56)', '12%'."""
    try:
        return _calc(metric, values)
    except ValueError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    # On Windows, importing numpy/onnxruntime for the first time while the stdio reader thread is blocked
    # on stdin can deadlock, so load the model before serving. --no-warmup: calculator-only process.
    if "--no-warmup" not in sys.argv:
        from common import embed_query

        embed_query("warm up")
    mcp.run()
