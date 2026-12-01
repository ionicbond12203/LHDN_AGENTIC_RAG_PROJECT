"""Source records shared by retrieval, tools and the interface."""

from dataclasses import dataclass
from urllib.parse import urlsplit

OFFICIAL_DOMAINS = ("hasil.gov.my", "mof.gov.my")


def official_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        return (
            parsed.scheme == "https"
            and parsed.username is None
            and parsed.port in (None, 443)
            and not any(character.isspace() or character in '\\()<>"[]' for character in url)
            and any(host == domain or host.endswith(f".{domain}") for domain in OFFICIAL_DOMAINS)
        )
    except ValueError:
        return False


@dataclass(frozen=True)
class Evidence:
    id: str
    kind: str
    title: str
    url: str
    excerpt: str
    pr_id: str = ""
    lang: str = ""
    issue_date: str = ""
    page: int | None = None
    status: str = ""
    superseded_by: str = ""
    distance: float | None = None
    retrieved_at: str = ""
