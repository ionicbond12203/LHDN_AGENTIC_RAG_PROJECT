import hashlib


def validate_pdf(path, row):
    # Match the reviewed PDF bytes so the stored edition and page references stay valid.
    with path.open("rb") as pdf:
        if hashlib.file_digest(pdf, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Review the changed PDF for {row['pr_id']} before indexing.")
