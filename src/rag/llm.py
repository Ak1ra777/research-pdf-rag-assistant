import os

from langchain_openai import ChatOpenAI

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_ROUTER_URL = "https://router.huggingface.co/v1"


def get_llm() -> ChatOpenAI:
    """Return a ChatOpenAI-compatible client connected to Hugging Face Router."""
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise ValueError("HUGGINGFACEHUB_API_TOKEN is missing from environment variables.")

    return ChatOpenAI(
        model=os.getenv("HF_MODEL_ID", DEFAULT_MODEL_ID),
        base_url=os.getenv("HUGGINGFACE_ROUTER_URL", DEFAULT_ROUTER_URL),
        api_key=hf_token,
        max_tokens=512,
        temperature=0.1,
    )


def get_llama_llm() -> ChatOpenAI:
    """Backward-compatible alias for older imports."""
    return get_llm()
