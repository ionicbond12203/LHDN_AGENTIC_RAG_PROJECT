"""Exclusive access to the single local model slot, shared by the UI and CLIs."""
import os
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from filelock import FileLock, Timeout
from langchain_openai import OpenAIEmbeddings

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8-sig")
BASE = "http://127.0.0.1:1234"
TOKEN = os.getenv("LM_STUDIO_API_KEY") or "lm-studio"
QUERY_TASK = "Given a Malaysian tax question, retrieve relevant official tax ruling passages that answer it."


@contextmanager
def model_slot():
    directory = ROOT / "data"
    directory.mkdir(exist_ok=True)
    try:
        with FileLock(directory / "demo-model.lock", timeout=0):
            yield
    except Timeout:
        raise RuntimeError("Another demo request is using LM Studio. Try again when it finishes.") from None


def native(method: str, path: str, **kwargs) -> dict:
    # Use the native API to manage models. Inference clients use the separate /v1 endpoints.
    with httpx.Client(trust_env=False, timeout=5 if method == "GET" else 180) as client:
        response = client.request(method, BASE + "/api/v1/models" + path,
                                  headers={"Authorization": "Bearer " + TOKEN}, **kwargs)
    if response.is_error:
        raise RuntimeError(f"LM Studio {path or 'catalog'} returned HTTP {response.status_code}. Check the server and local token.")
    return response.json()


def catalog():
    return native("GET", "")["models"]


def loaded(models):
    return [(model["key"], instance) for model in models for instance in model["loaded_instances"]]


def unload_all():
    # Unload uses the running instance ID. Loading uses the downloaded model key.
    for _, instance in loaded(catalog()):
        native("POST", "/unload", json={"instance_id": instance["id"]})
    # Wait for the catalog to report an empty slot before another model can load.
    for _ in range(20):
        if not loaded(catalog()):
            return
        time.sleep(0.25)
    raise RuntimeError("LM Studio still reports a loaded model. Stop here and unload it manually.")


def select_model(models, role):
    if role == "embedding":
        matches = [m for m in models if m["type"] == "embedding" and "qwen3-embedding-8b" in m["key"].lower()
                   and (m.get("quantization") or {}).get("name") == "Q4_K_M"]
    else:
        override = os.getenv("LOCAL_QWEN_MODEL")
        sizes = ("qwen3.5-4b", "qwen3.5-9b")
        matches = [m for m in models if m["type"] == "llm"
                   and any(size in m["key"].lower() for size in sizes)
                   and (m["key"] == override if override else
                        "qwen3.5-9b" in m["key"].lower() and (m.get("quantization") or {}).get("name") == "Q4_K_M")]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one downloaded Qwen {role} matching the configuration. Check LM Studio's Models tab.")
    return matches[0]["key"]


def ensure_model(role: str) -> tuple[str, str]:
    """Call under model_slot(). Return the verified catalog key and inference instance ID."""
    models = catalog()
    key = select_model(models, role)
    current = loaded(models)
    if len(current) == 1 and current[0][0] == key:
        instance = current[0][1]
        # Reuse a running generator only when it has the demo's expected context length.
        if role == "embedding" or instance["config"].get("context_length") == 4096:
            return key, instance["id"]
    unload_all()  # Includes verifying an empty catalog before every load.
    options = {"context_length": 4096}
    if role == "generation":
        options["eval_batch_size"] = 64
    reply = native("POST", "/load", json={"model": key, **options})
    current = loaded(catalog())
    if len(current) != 1 or current[0][0] != key or current[0][1]["id"] != reply["instance_id"]:
        raise RuntimeError("Could not verify exactly one requested model. Inspect LM Studio before retrying.")
    if role == "generation" and current[0][1]["config"].get("context_length") != 4096:
        raise RuntimeError("The local generator did not load with the requested 4096-token context.")
    return key, reply["instance_id"]


def embedding_client(instance_id: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(base_url=BASE + "/v1", api_key=TOKEN, model=instance_id,
                            check_embedding_ctx_length=False, chunk_size=4, max_retries=0,
                            timeout=180, http_client=httpx.Client(trust_env=False))


def embed_question(client: OpenAIEmbeddings, question: str) -> list[float]:
    # Qwen expects this instruction format for search questions. Ingestion embeds raw PDF chunks.
    return client.embed_query(f"Instruct: {QUERY_TASK}\nQuery:{question}")
