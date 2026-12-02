import re


def named_ruling(text: str) -> str | None:
    match = re.search(r"\b(?:PR|public ruling)\s*(?:no\.?\s*)?(\d{1,2})\s*/\s*(\d{4})\b", text, re.I)
    if match:
        # Normalize citations such as PR 4/2024 to the ID stored in the index.
        return f"PR_{match[2]}_{int(match[1]):02d}"
    return None


def ruling_scope(question, pr_id=None, status="active", page=None):
    # A named edition may be superseded. An unqualified question searches active rulings.
    pr_id = pr_id or named_ruling(question)
    if page is not None:
        if not pr_id or page < 1:
            raise ValueError("A PDF page lookup needs a ruling ID and a positive physical page number.")
        return {"$and": [{"lang": "en"}, {"pr_id": pr_id}, {"page": page}]}
    if pr_id:
        return {"$and": [{"lang": "en"}, {"pr_id": pr_id}]}
    if status == "all":
        return {"lang": "en"}
    return {"$and": [{"lang": "en"}, {"status": status}]}
