"""Chunking: structure-aware (tables kept with headers) and fixed-size.

Pure functions over a list of Blocks; token counting is injectable so tests run
without downloading the tokenizer.
"""
import re
from dataclasses import dataclass, field
from typing import Callable

ITEM_RE = re.compile(r"^\s*item\s+\d+[a-c]?\b", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


@dataclass
class Block:
    kind: str                      # 'heading' | 'text' | 'table'
    text: str = ""                 # heading/text content
    rows: list = field(default_factory=list)   # table rows: list[list[str]]


@dataclass
class Chunk:
    section_title: str
    content: str
    tokens: int


def table_to_lines(rows):
    return [" | ".join(c for c in r) for r in rows if any(c.strip() for c in r)]


def _split_oversize(text, max_tok, count):
    """Split text on sentence boundaries, then on words, so each piece <= max_tok."""
    expanded = []
    for p in SENT_RE.split(text):
        if count(p) <= max_tok:
            expanded.append(p)
            continue
        cur_w = ""
        for w in p.split():
            trial = (cur_w + " " + w).strip()
            if cur_w and count(trial) > max_tok:
                expanded.append(cur_w)
                cur_w = w
            else:
                cur_w = trial
        if cur_w:
            expanded.append(cur_w)
    out, cur = [], ""
    for p in expanded:
        trial = (cur + " " + p).strip()
        if cur and count(trial) > max_tok:
            out.append(cur)
            cur = p
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def structure_chunks(blocks, count: Callable[[str], int], min_tok=400, max_tok=510, lead_tok=80):
    """Section-aware chunks of min_tok..max_tok tokens (smaller only at section ends).

    Tables are atomic units kept with a short lead-in line (their caption/header
    text). A table larger than max_tok is split by rows, repeating lead-in and
    header row in every piece.
    """
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tok = 0
    title = ""
    chunk_title = ""

    def flush():
        nonlocal buf, buf_tok, chunk_title
        if buf:
            content = "\n".join(buf).strip()
            if content:
                chunks.append(Chunk(chunk_title or title, content, count(content)))
        buf, buf_tok, chunk_title = [], 0, title

    def add(unit):
        nonlocal buf_tok, chunk_title
        t = count(unit)
        if buf and buf_tok + t > max_tok:
            flush()
        if not buf:
            chunk_title = title
        buf.append(unit)
        buf_tok += t

    for b in blocks:
        if b.kind == "heading":
            h = b.text.strip()
            if not h:
                continue
            if ITEM_RE.match(h) or buf_tok >= min_tok:
                flush()
                title = h
                chunk_title = h
            else:
                if not buf:
                    title = h
                    chunk_title = h
                add(h)
        elif b.kind == "text":
            t = b.text.strip()
            if not t:
                continue
            if count(t) > max_tok:
                for piece in _split_oversize(t, max_tok, count):
                    add(piece)
            else:
                add(t)
        elif b.kind == "table":
            lines = table_to_lines(b.rows)
            if not lines:
                continue
            # lead-in: take a short trailing text unit out of the buffer so the table keeps its header
            lead = ""
            if buf and count(buf[-1]) <= lead_tok:
                lead = buf.pop()
                buf_tok -= count(lead)
            prefix = lead + "\n" if lead else ""
            whole = prefix + "\n".join(lines)
            if count(whole) <= max_tok:
                add(whole)
                continue
            flush()
            header, body = lines[0], lines[1:]
            base = count(prefix + header)
            group, g_tok = [], 0

            def emit():
                nonlocal group, g_tok
                buf.append(prefix + header + "\n" + "\n".join(group))
                flush()
                group, g_tok = [], 0

            for ln in body:
                lt = count(ln)
                if group and base + g_tok + lt > max_tok:
                    emit()
                group.append(ln)
                g_tok += lt
            if group:
                emit()
    flush()
    return chunks


def blocks_to_text(blocks):
    parts = []
    for b in blocks:
        if b.kind == "table":
            parts.extend(table_to_lines(b.rows))
        elif b.text.strip():
            parts.append(b.text.strip())
    return "\n".join(parts)


def fixed_chunks(text: str, offsets_fn, size=500, overlap=50):
    """Fixed-size token windows. offsets_fn(text) -> list of (start, end) char offsets per token."""
    offs = offsets_fn(text)
    out, step, i = [], size - overlap, 0
    while i < len(offs):
        window = offs[i : i + size]
        out.append(Chunk("", text[window[0][0] : window[-1][1]], len(window)))
        if i + size >= len(offs):
            break
        i += step
    return out
