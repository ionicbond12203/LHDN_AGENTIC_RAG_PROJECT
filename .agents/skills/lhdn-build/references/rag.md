# Rag reference

Consult the official LangChain PDF loader, text splitter and Chroma documentation; check original corpus manifest and files.

## Reuse the existing corpus

Repo: https://github.com/ionicbond12203/lhdn_corpus

The repository has a downloader, `manifest.csv`, `data/metadata.json` and `requirements.txt`. The actual PDF files are gitignored. Historical metadata dated 2026-09-23 records 36 downloads, zero failures, 18 EN/BM pairs. The manifest marks 32 files active and 4 superseded; these are snapshot labels, not a live legal guarantee.

```powershell
# Only if a local repo does not already exist at the target:
git clone https://github.com/ionicbond12203/lhdn_corpus.git ../lhdn_corpus
uv run python ../lhdn_corpus/download_lhdn.py --dry-run --active-only
# Only if necessary, fetch PDFs using the existing downloader:
uv run python ../lhdn_corpus/download_lhdn.py --active-only
```

This downloader selects both languages with `--active-only`; downloading is not the same as indexing. If local PDFs exist, skip network download. If download failures occur, use valid available files and explicitly report the missing documents. If old links fail, check the official Public Rulings index and verify replacement URLs, rather than inventing URLs. Do not modify the original repo; record verified overrides in the application if necessary. The downloader may regenerate metadata; do not assume the historical metadata proves present local files. Preserve original source provenance.

### MVP index selection

Start with English active documents only: `PR_2025_07`, `PR_2022_05`, `PR_2023_03` (historically 68, 45, 21 pages). To reduce indexing latency, first smoke test a single document and a small batch of chunks. Add the other two after success. Measure actual indexing time; if slow, keep the first document working and disclose the reduced scope. Make the selection configurable and persist the list of actually indexed files. Later index the old `PR_2023_06` and `PR_2024_04` for a real version-filtering test, and expand the EN/BM corpus only if time permits.

`manifest.csv` fields: `pr_id,lang,title,topic,status,superseded_by,issue_date,url`. Metadata additionally has `local_path,sha256,bytes,pages,avg_chars_per_page,text_extractable`. Resolve paths relative to the corpus root, not application root; normalize Windows backslashes for portability. Match expected file by `pr_id` and language. Validate local file presence, actual page text and hash where appropriate. Use actual available files and do not report historical counts as current indexed counts.

**Issue date is not year of assessment.** Never set `assessment_year=2025` globally. Extract applicability years only where the text supports them. Retain old rulings for historical queries, but default to `status=active`, `lang=en`. Current-law questions require official web verification; older rulings may remain relevant, and a newer issue date does not necessarily imply applicability to every year.

## Ingestion and persistent retrieval

Create `src/ingestion.py` and `src/retriever.py`. Run ingestion explicitly via `uv run python -m src.ingestion`; never re-embed documents on every Streamlit rerun.

- Use `PyMuPDFLoader` in page mode; keep one-based physical PDF page numbers for user-visible citations (loader page index is usually zero-based). Clearly distinguish printed page number if available.
- Attach `pr_id`, title, `lang`, topic, snapshot status, `superseded_by`, `issue_date`, official `source_url`, file hash, physical page and stable `chunk_id` to each chunk. Store only Chroma-compatible scalar metadata; omit nulls.
- Use RecursiveCharacterTextSplitter around 900–1200 characters, overlap 100–200 characters initially. These are character counts, not tokens. Preserve page/section boundaries. Inspect extracted financial tables and examples; avoid numerical answers when row/header context is lost. Report scanned or failed pages; OCR is not required for P0.
- Compute stable IDs from source hash + PR ID + page + chunk ordinal; use idempotent indexing or an explicit rebuild. Track actual corpus/model/dimension/chunking/query instruction in a local index manifest. Persist ChromaDB and verify reopen works; do not silently mix embeddings from different configurations.
- Configure cosine metric using installed Chroma API; verify configuration with current installed version. Default metadata filter `{"$and":[{"status":"active"},{"lang":"en"}]}`. Do not default-filter on publication year as an assessment year. Add deliberate historical retrieval only if needed and label superseded evidence clearly.
- Retrieve top 4 and return bounded text, source IDs and metadata. Similarity alone does not establish evidence sufficiency. Verify by inspecting actual top results and known passages before connecting the agent.
