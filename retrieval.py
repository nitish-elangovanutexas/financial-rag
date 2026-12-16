"""Vector retrieval over document_chunks with metadata filters."""
import psycopg

from common import embed_query, get_conn

_conn = None


def _connection():
    global _conn
    if _conn is None or _conn.closed:
        _conn = get_conn()
        _conn.autocommit = True
        try:
            _conn.execute("set hnsw.iterative_scan = relaxed_order")   # keep filtered ANN queries from under-returning
            _conn.execute("set hnsw.ef_search = 100")
        except Exception:
            pass
    return _conn


def retrieve(query, entity=None, source_type=None, fiscal_year=None, date_from=None, date_to=None,
             doc_id=None, chunk_mode="structure", top_k=5, query_vec=None):
    """Return top_k chunks by cosine similarity. chunk_mode picks 10-K chunking ('structure'|'fixed');
    complaints are stored once with chunk_mode 'all' and are always eligible."""
    vec = query_vec if query_vec is not None else embed_query(query)
    where, params = ["metadata->>'chunk_mode' in (%s, 'all')"], [chunk_mode]
    if entity:
        where.append("entity = %s"); params.append(entity.upper())
    if source_type:
        where.append("source_type = %s"); params.append(source_type)
    if fiscal_year:
        where.append("(metadata->>'fiscal_year' = %s or (source_type <> '10-K' and extract(year from filing_date) = %s))")
        params += [str(fiscal_year), int(fiscal_year)]
    if date_from:
        where.append("filing_date >= %s"); params.append(date_from)
    if date_to:
        where.append("filing_date <= %s"); params.append(date_to)
    if doc_id:
        where.append("doc_id = %s"); params.append(doc_id)
    sql = f"""select chunk_id, doc_id, source_type, entity, filing_date, section_title, chunk_index, content, metadata,
                     1 - (embedding <=> %s) as score
              from document_chunks where {' and '.join(where)}
              order by embedding <=> %s limit %s"""
    args = [vec, *params, vec, int(top_k)]
    try:
        cur = _connection().execute(sql, args)
    except psycopg.OperationalError:       # Neon drops idle connections: reconnect once
        global _conn
        _conn = None
        cur = _connection().execute(sql, args)
    out = []
    for r in cur.fetchall():
        out.append({"chunk_id": r[0], "doc_id": r[1], "source_type": r[2], "entity": r[3],
                    "filing_date": r[4].isoformat() if r[4] else None, "section_title": r[5], "chunk_index": r[6],
                    "content": r[7], "metadata": r[8], "score": round(float(r[9]), 4)})
    return out
