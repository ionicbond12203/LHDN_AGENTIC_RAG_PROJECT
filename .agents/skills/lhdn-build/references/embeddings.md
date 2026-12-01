# Embeddings reference

Read LM Studio, LangChain OpenAIEmbeddings and Qwen model-card references from the engineering rules before implementation.

## LM Studio: existing embedding models

Owner's LM Studio library shows Qwen3 Embedding 4B Q4_K_M (2.5 GB) and 8B Q4_K_M (4.7 GB). These are model file sizes, not full memory usage. Default to 4B; 8B is optional and should not be benchmarked before the core demo works. Do not assume the full model identifier from the truncated UI labels.

Manual owner setup if server is not already running:

1. Open LM Studio > Model Server (Developer in some versions).
2. Load Qwen3 Embedding 4B Q4_K_M. Start the local server at port 1234 (or use the actual configured port).
3. Bind to loopback only; do not enable LAN access. Use actual token if server authentication is enabled.
4. In PowerShell inspect the available models:

```powershell
(Invoke-RestMethod 'http://127.0.0.1:1234/v1/models').data | Select-Object id
```

If authentication is required, pass the configured bearer token via a local environment variable. Copy the exact 4B embedding model ID into `EMBEDDING_MODEL` in `.env`. The server may list unloaded models too; a successful embeddings request is the definitive check.

```powershell
$modelId = Read-Host 'Exact embedding model ID'
$body = @{model=$modelId; input=@('Malaysian individual income tax')} | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:1234/v1/embeddings' -ContentType 'application/json' -Body $body
$r.data[0].embedding.Count
```

Verify a finite, non-empty vector and record actual dimension; 4B supports up to 2560 dimensions, but the real endpoint output is authoritative. Do not print the full vector. Verify multiple inputs return correctly ordered vectors of equal dimension. If batch input fails, fall back to one input per request and report it. Do not silently change models or dimensions. A different model, quantization, embedding preprocessing, dimension or chunking configuration requires a fresh collection/re-index, even if dimensions happen to match.

### Prefer the documented LangChain embedding integration

First verify the official `langchain_openai.OpenAIEmbeddings` reference and the LM Studio endpoint. Use the existing local model rather than OpenAI's hosted embedding models. The API reference documents `base_url` and `check_embedding_ctx_length=False` for non-OpenAI compatible providers so raw text, not OpenAI token IDs, is sent. Example baseline (verify arguments against installed versions and smoke test):

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model=embedding_model_id,  # exact local model identifier
    base_url="http://127.0.0.1:1234/v1",
    api_key=lm_studio_api_key,
    check_embedding_ctx_length=False,
    chunk_size=8,  # number of texts per request, not text-splitter length
    max_retries=1,
    request_timeout=60,
)
```

Use configured values instead of literal values in production. Keep the endpoint on loopback, pass a local dummy key only when authentication is disabled, and never fall back to a public embedding endpoint. Test `.embed_query()` and `.embed_documents()` against the actual server. Verify raw text handling, dimensions, finite non-empty vectors, input/output count and batching. Do not assume all OpenAI options are supported by LM Studio. Do not set `dimensions` unless tested and intended.

Add only a thin implementation of the documented LangChain `Embeddings` interface if necessary to distinguish query instruction from document input and validate vectors. Delegate to the standard integration rather than writing a new HTTP client by default. If the documented integration is incompatible with the loaded LM Studio server after a real smoke test, use LM Studio's documented OpenAI-compatible SDK or a small `requests` adapter, explain the exact reason in `docs/IMPLEMENTATION_REFERENCES.md`, and test response ordering and errors. No PyTorch or additional embedding model download.

For Qwen3 embedding, apply the model's query-side instruction once (raw documents, no query instruction on documents):

```python
instruction = "Given a Malaysian tax question, retrieve relevant official tax ruling passages that answer it."
query_text = f"Instruct: {instruction}\nQuery:{query}"
```

Verify that the serving runtime does not already inject this template. If it does, avoid double formatting. Use consistent preprocessing and record it in the index manifest. Use cosine distance (and optionally L2-normalise vectors consistently). Never change the instruction without considering retrieval evaluation and index compatibility.
