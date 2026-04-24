from typing import Any

from langchain_core.output_parsers import StrOutputParser  # type: ignore
from langchain_core.prompts import ChatPromptTemplate  # type: ignore
from langchain_core.runnables import RunnablePassthrough  # type: ignore

from .llm import get_llm
from .vector_store import get_retriever

RAG_PROMPT_TEMPLATE = """
<|im_start|>system
You are a precision-focused AI Research Assistant.
You have access to a specific set of Retrieval Augmented Generation (RAG) documents.

STRICT RULES:
1. Answer the user's question based ONLY on the provided context.
2. If the answer is not in the context, strictly state: "I don't know based on the provided documents."
3. Do not use outside knowledge or make up facts.
4. Always cite the Source filename.

<|im_end|>
<|im_start|>user
--- CONTEXT ---
{context}

--- QUESTION ---
{question}
<|im_end|>
<|im_start|>assistant
"""

PROMPT = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)


def _format_docs(docs: list[Any]) -> str:
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def _source_from_doc(doc: Any) -> dict[str, Any]:
    metadata = doc.metadata or {}
    page = metadata.get("page")
    if isinstance(page, int):
        page += 1

    snippet = " ".join(doc.page_content.split())
    return {
        "source": metadata.get("source", "Unknown"),
        "page": page,
        "snippet": snippet[:240],
    }


def _sources_from_docs(docs: list[Any]) -> list[dict[str, Any]]:
    sources = []
    seen = set()
    for doc in docs:
        source = _source_from_doc(doc)
        key = (source["source"], source["page"], source["snippet"])
        if key not in seen:
            seen.add(key)
            sources.append(source)
    return sources


def get_rag_chain():
    retriever = get_retriever()
    llm = get_llm()

    rag_chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


def answer_question(question: str) -> dict[str, Any]:
    """Retrieve context, generate an answer, and return source citations."""
    docs = get_retriever().invoke(question)
    chain = PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": _format_docs(docs), "question": question})
    return {"answer": answer, "sources": _sources_from_docs(docs)}
