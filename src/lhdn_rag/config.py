import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", encoding="utf-8-sig")
BASE = "http://127.0.0.1:1234"
TOKEN = os.getenv("LM_STUDIO_API_KEY") or "lm-studio"
QUERY_TASK = "Given a Malaysian tax question, retrieve relevant official tax ruling passages that answer it."

INDEX = ROOT / "data/chroma_qwen8b"
INFO = INDEX / "index.json"
COLLECTION = "lhdn_qwen8b_en"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"

CHUNK_SIZE, OVERLAP = 1100, 180
RULINGS = ROOT / "metadata/rulings.csv"
GOLDEN_QUESTIONS = ROOT / "evaluation/golden_questions.json"
