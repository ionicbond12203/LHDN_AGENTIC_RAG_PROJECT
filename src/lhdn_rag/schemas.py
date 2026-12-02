from typing import TypedDict


class Answer(TypedDict):
    answer: str
    sources: list[dict]
    calls: list[dict]
    model: str
