import os

from langchain_google_genai import ChatGoogleGenerativeAI


def gemini_model():
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("GEMINI_MODEL"):
        raise RuntimeError("Set GEMINI_API_KEY and GEMINI_MODEL in .env, or select Local Qwen.")
    return ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], api_key=os.environ["GEMINI_API_KEY"],
                                  vertexai=False, max_tokens=1200, timeout=60, max_retries=0)
