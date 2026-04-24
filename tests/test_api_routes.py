import asyncio

from src.api import routes


def test_chat_endpoint_returns_answer_and_sources(monkeypatch):
    def fake_answer_question(question: str):
        assert question == "What is covered?"
        return {
            "answer": "The document covers DevOps fundamentals.",
            "sources": [
                {
                    "source": "syllabus.pdf",
                    "page": 2,
                    "snippet": "DevOps fundamentals and CI/CD.",
                }
            ],
        }

    monkeypatch.setattr(routes, "answer_question", fake_answer_question)

    response = asyncio.run(
        routes.chat_endpoint(routes.QueryRequest(question="What is covered?"))
    )

    assert response.answer == "The document covers DevOps fundamentals."
    assert response.sources[0].source == "syllabus.pdf"
    assert response.sources[0].page == 2
