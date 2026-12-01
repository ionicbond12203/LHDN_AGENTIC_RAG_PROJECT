"""Use the local Qwen model through LangChain's OpenAI-compatible integration."""

import math

import httpx
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APIError, APIStatusError

from src.config import ServiceError, Settings, load_settings

QUERY_INSTRUCTION = (
    "Given a Malaysian tax question, retrieve relevant official tax ruling passages that answer it."
)


def embedding_service_status(settings: Settings) -> str:
    """Check the loopback model list without running inference."""
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=2) as client:
            response = client.get(
                f"{settings.lm_studio_base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {settings.lm_studio_api_key or 'lm-studio'}"},
            )
            response.raise_for_status()
            ids = {item["id"] for item in response.json()["data"]}
    except httpx.HTTPStatusError as error:
        return f"Server returned HTTP {error.response.status_code}"
    except (httpx.RequestError, ValueError, TypeError, KeyError):
        return "Server unreachable or model list unavailable"
    if not settings.embedding_model:
        return "Connected · set EMBEDDING_MODEL"
    if settings.embedding_model not in ids:
        return "Connected · configured model absent"
    return "Connected · configured model listed"


class QwenEmbeddings(Embeddings):
    def __init__(self, settings: Settings):
        if not settings.embedding_model:
            raise ServiceError("Set EMBEDDING_MODEL to the verified LM Studio model ID in .env.")
        self.client = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.lm_studio_base_url,
            api_key=settings.lm_studio_api_key or "lm-studio",
            check_embedding_ctx_length=False,
            chunk_size=settings.embed_batch_size,
            timeout=settings.embed_timeout,
            max_retries=0,
            openai_proxy="",
            http_client=httpx.Client(trust_env=False, follow_redirects=False),
        )
        self.dimension: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self.client.embed_documents(texts)
        except APIConnectionError:
            raise ServiceError("Cannot reach LM Studio embeddings. Check the local server and model.") from None
        except APIStatusError as error:
            raise ServiceError(
                f"LM Studio rejected the embedding request (HTTP {error.status_code}). "
                "Check the model ID, server token and embedding batch size."
            ) from None
        except (APIError, AttributeError, KeyError, TypeError, ValueError):
            raise ServiceError("LM Studio returned an invalid embedding response.") from None
        if len(vectors) != len(texts) or not vectors[0]:
            raise ServiceError("LM Studio returned an unexpected number of embeddings or an empty vector.")
        dimension = self.dimension or len(vectors[0])
        for vector in vectors:
            if len(vector) != dimension or not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in vector
            ) or not any(vector):
                raise ServiceError("LM Studio returned an invalid vector or a changed embedding dimension.")
        self.dimension = dimension
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([f"Instruct: {QUERY_INSTRUCTION}\nQuery:{text}"])[0]


def main() -> None:
    settings = load_settings()
    embeddings = QwenEmbeddings(settings)
    texts = ["Malaysian individual income tax", "Employment benefits in kind"]
    query = embeddings.embed_query(texts[0])
    batch = embeddings.embed_documents(texts)
    singles = [embeddings.embed_documents([text])[0] for text in texts]
    for actual, expected in zip(batch, singles, strict=True):
        if not all(
            math.isclose(left, right, rel_tol=1e-3, abs_tol=1e-5)
            for left, right in zip(actual, expected, strict=True)
        ):
            raise ServiceError("Embedding batch vectors differ from the equivalent single requests.")
    print(f"{settings.embedding_model}: query dimension {len(query)}, batch of {len(batch)} in input order.")


if __name__ == "__main__":
    try:
        main()
    except ServiceError as error:
        raise SystemExit(str(error)) from None
