from chunking import Block, fixed_chunks, structure_chunks


def count(s):          # whitespace tokens: deterministic, no model download
    return len(s.split())


def words(n, tag="w"):
    return " ".join(f"{tag}{i}" for i in range(n)) + "."


def test_chunks_respect_max_and_min():
    blocks = [Block("heading", "Item 1. Business")] + [Block("text", words(60, f"p{i}x")) for i in range(40)]
    chunks = structure_chunks(blocks, count, min_tok=400, max_tok=510)
    assert len(chunks) > 3
    assert all(c.tokens <= 510 for c in chunks)
    assert all(c.tokens >= 400 for c in chunks[:-1])
    assert all(c.section_title == "Item 1. Business" for c in chunks)


def test_item_heading_starts_new_chunk_and_sets_title():
    blocks = [Block("heading", "Item 1. Business"), Block("text", words(50)),
              Block("heading", "Item 1A. Risk Factors"), Block("text", words(50, "r"))]
    chunks = structure_chunks(blocks, count)
    assert [c.section_title for c in chunks] == ["Item 1. Business", "Item 1A. Risk Factors"]
    assert "r0" in chunks[1].content and "r0" not in chunks[0].content


def test_table_stays_whole_with_lead_in():
    rows = [["($ in millions)", "2025", "2024"], ["Net income", "58,000", "54,000"], ["Revenue", "180,000", "170,000"]]
    blocks = [Block("text", words(300)), Block("text", "Selected financial data"), Block("table", rows=rows),
              Block("text", words(300, "z"))]
    chunks = structure_chunks(blocks, count)
    holder = [c for c in chunks if "Net income | 58,000" in c.content]
    assert len(holder) == 1
    c = holder[0].content
    assert "Selected financial data" in c and "($ in millions) | 2025 | 2024" in c and "Revenue | 180,000" in c


def test_large_table_split_repeats_header():
    rows = [["Item", "2025", "2024"]] + [[f"line{i}", f"{i}00", f"{i}11"] for i in range(400)]
    chunks = structure_chunks([Block("text", "Loan balances"), Block("table", rows=rows)], count, max_tok=100)
    assert len(chunks) > 3
    for c in chunks:
        assert c.tokens <= 100
        assert c.content.startswith("Loan balances\nItem | 2025 | 2024")
    all_rows = "\n".join(c.content for c in chunks)
    assert all(f"line{i} |" in all_rows for i in range(400))      # nothing dropped


def test_oversize_paragraph_is_split():
    chunks = structure_chunks([Block("text", " ".join(f"Sentence number {i} is here." for i in range(300)))], count)
    assert all(c.tokens <= 510 for c in chunks) and len(chunks) >= 3


def test_fixed_chunks_window_and_overlap():
    text = " ".join(f"t{i}" for i in range(1200))

    def offsets(t):
        out, pos = [], 0
        for w in t.split(" "):
            out.append((pos, pos + len(w)))
            pos += len(w) + 1
        return out

    chunks = fixed_chunks(text, offsets, size=500, overlap=50)
    assert [c.tokens for c in chunks][:2] == [500, 500]
    assert chunks[0].content.split()[-50:] == chunks[1].content.split()[:50]     # 50-token overlap
    assert chunks[-1].content.endswith("t1199")
