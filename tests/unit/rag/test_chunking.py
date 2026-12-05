from app.rag import chunking


def test_fixed_size_overlap_and_offsets():
    text = "abcdefghij" * 10  # 100 chars
    chunks = chunking.fixed_size(text, size=40, overlap=10)
    assert all(c.char_end - c.char_start <= 40 for c in chunks)
    assert chunks[0].char_start == 0
    assert chunks[1].char_start == 30  # step = size - overlap
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_recursive_respects_size():
    text = "\n\n".join(f"Paragraph {i} " + "x" * 300 for i in range(5))
    chunks = chunking.recursive(text, size=400, overlap=50)
    assert all(len(c.text) <= 400 for c in chunks)
    assert len(chunks) >= 5


def test_sentence_aware_keeps_sentences_together():
    text = "First sentence. Second one here. Third and final sentence."
    chunks = chunking.sentence_aware(text, max_chars=35)
    assert len(chunks) >= 2
    assert all(c.text.strip() for c in chunks)


def test_section_aware_tags_section_titles():
    text = "# Intro\nHello world.\n\n## Details\nMore info here."
    chunks = chunking.section_aware(text, max_chars=200)
    titles = {c.section_title for c in chunks}
    assert "Intro" in titles and "Details" in titles


def test_unknown_strategy_raises():
    import pytest
    with pytest.raises(ValueError):
        chunking.chunk("x", strategy="nope")
