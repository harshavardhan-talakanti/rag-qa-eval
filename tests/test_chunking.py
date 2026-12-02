import pytest

from app.chunking import chunk_text


def test_short_doc_is_one_chunk_with_title_split_off():
    chunks = chunk_text("a.md", "# My Title\n\nHello world. This is short.", max_words=50, overlap=5)
    assert len(chunks) == 1
    assert chunks[0].title == "My Title"
    assert chunks[0].text == "Hello world. This is short."
    assert chunks[0].embed_text.startswith("My Title. ")
    assert chunks[0].chunk_id == "a.md::0"


def test_chunks_respect_max_words_and_overlap():
    text = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(30)) for p in range(4))  # 4 paragraphs x 30 words
    chunks = chunk_text("a.md", text, max_words=70, overlap=10)
    assert len(chunks) >= 2
    assert all(len(c.text.split()) <= 70 for c in chunks)
    # the last 10 words of chunk 0 reappear at the start of chunk 1
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_long_paragraph_is_split_by_words():
    text = " ".join(f"x{i}" for i in range(250))
    chunks = chunk_text("a.md", text, max_words=100, overlap=20)
    assert len(chunks) == 3
    assert all(len(c.text.split()) <= 100 for c in chunks)
    covered = {w for c in chunks for w in c.text.split()}
    assert covered == {f"x{i}" for i in range(250)}  # nothing lost


def test_invalid_args():
    with pytest.raises(ValueError):
        chunk_text("a.md", "text", max_words=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("a.md", "text", max_words=0)
