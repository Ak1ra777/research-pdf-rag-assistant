from types import SimpleNamespace

from src.rag.chain import _format_docs, _sources_from_docs


def _doc(text: str, source: str = "paper.pdf", page: int = 0):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page": page})


def test_format_docs_includes_source_metadata():
    docs = [_doc("Chunk one."), _doc("Chunk two.", source="notes.pdf", page=2)]

    formatted = _format_docs(docs)

    assert "[Source: paper.pdf]" in formatted
    assert "Chunk one." in formatted
    assert "[Source: notes.pdf]" in formatted
    assert "Chunk two." in formatted


def test_sources_from_docs_are_deduplicated_and_one_based_pages():
    docs = [_doc("A long retrieved passage."), _doc("A long retrieved passage.")]

    sources = _sources_from_docs(docs)

    assert sources == [
        {
            "source": "paper.pdf",
            "page": 1,
            "snippet": "A long retrieved passage.",
        }
    ]
