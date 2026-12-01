"""Reuse the upstream manifest, metadata and downloader without writing tracked files."""

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import ServiceError, load_settings
from src.evidence import official_url

MVP_RULINGS = ("PR_2026_05", "PR_2025_07", "PR_2022_05", "PR_2023_03", "PR_2024_04", "PR_2023_06")
RULING_ID = re.compile(r"PR_\d{4}_\d{2}")

def load_manifest(root: Path) -> list[dict[str, str]]:
    try:
        with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    except OSError:
        raise ServiceError("Corpus manifest is missing. Clone lhdn_corpus into CORPUS_DIR.") from None
    for row in rows:
        # The LHDN index lists PR 5/2026 as the successor to PR 7/2025 (checked 2026-12-01).
        if row["pr_id"] == "PR_2025_07":
            row.update(status="superseded", superseded_by="PR_2026_05")
    if not any(row["pr_id"] == "PR_2026_05" and row["lang"] == "en" for row in rows):
        rows.append({
            "pr_id": "PR_2026_05",
            "lang": "en",
            "title": "Taxation of a Resident Individual Part I – Gifts or Contributions and Allowable Deductions",
            "topic": "deductions_reliefs",
            "status": "active",
            "superseded_by": "",
            "issue_date": "2026-11-04",
            "url": "https://www.hasil.gov.my/wp-content/uploads/20261104-PR-5_Taxation-Of-A-Resident-Individualpart-I-Gifts-Or-Contributions-And-Allowable-Deductions.pdf",
        })
    return rows


def load_metadata(root: Path) -> dict:
    """Prefer fresh downloader records and retain upstream metadata for existing PDFs."""
    records = {}
    for filename in ("metadata.json", "lhdn_agent_downloads.json"):
        path = root / "data" / filename
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            records.update({(row["pr_id"], row["lang"]): row for row in data["documents"]})
    return records


def pdf_path(root: Path, row: dict, metadata: dict) -> Path:
    pr_id, lang = row["pr_id"], row["lang"]
    if not RULING_ID.fullmatch(pr_id) or lang not in {"en", "bm"}:
        raise ServiceError("Unexpected ruling ID or language in the corpus manifest.")
    expected = root / "data" / "raw" / lang / f"{pr_id}_{lang}.pdf"
    if expected.is_file():
        return expected
    saved = metadata.get((pr_id, lang), {}).get("local_path")
    if saved:
        candidate = (root / saved.replace("\\", "/")).resolve()
        if candidate.is_relative_to(root.resolve()) and candidate.is_file():
            return candidate
    return expected


def download_mvp(root: Path) -> int:
    rows = [
        row for row in load_manifest(root)
        if row["pr_id"] in MVP_RULINGS and row["lang"] == "en"
    ]
    metadata = load_metadata(root)
    missing = [row for row in rows if not pdf_path(root, row, metadata).is_file()]
    if not missing:
        print("All selected English PDFs are already present.")
        return 0
    if any(not official_url(row["url"]) for row in missing):
        raise ServiceError("Selected download rows must use official HTTPS source URLs.")
    with TemporaryDirectory(prefix="lhdn-download-", dir=root.parent) as directory:
        staging = Path(directory)
        script = staging / "download_lhdn.py"
        shutil.copy2(root / script.name, script)
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(missing)
        result = subprocess.run([sys.executable, str(script)], check=False)
        report = staging / "data" / "metadata.json"
        if not report.is_file():
            raise ServiceError("The upstream downloader did not write a metadata report.")
        data = json.loads(report.read_text(encoding="utf-8"))
        target_report = root / "data" / "lhdn_agent_downloads.json"
        fresh = load_metadata(staging)
        for key, row in fresh.items():
            source = pdf_path(staging, row, fresh)
            target = pdf_path(root, row, {})
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
                metadata[key] = row
        data["documents"] = list(metadata.values())
        target_report.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(download_mvp(load_settings().corpus_dir))
    except (ServiceError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
