"""Build the selected chat model and expose one runtime to Streamlit and the CLI."""

import argparse
import json
from dataclasses import asdict, replace
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError

from src.config import PRIVATE_INPUT, ServiceError, Settings, load_settings
from src.graph import AgentResult, build_graph

MAX_QUESTION_LENGTH = 2000


def create_runtime(settings: Settings):
    if not settings.chat_api_key:
        raise ServiceError(
            f"{settings.chat_provider} is unavailable. Add {settings.chat_key_name} to .env to ask the agent."
        )
    if settings.llm_provider == "gemini":
        model = ChatGoogleGenerativeAI(
            model=settings.chat_model, api_key=settings.chat_api_key, vertexai=False,
            max_tokens=4096, timeout=settings.gemini_timeout, max_retries=1,
        )
    else:
        model_options = {"reasoning_format": "hidden"} if settings.chat_model.startswith("openai/gpt-oss-") else {}
        model = ChatGroq(
            model=settings.chat_model, api_key=settings.chat_api_key, temperature=0,
            max_tokens=4096, timeout=settings.groq_timeout, max_retries=0, **model_options,
        )
    return build_graph(settings, model)


def run_agent(
    question: str,
    history: list[tuple[str, str]] | None = None,
    *,
    settings: Settings | None = None,
    runtime=None,
) -> AgentResult:
    """Answer a public question with bounded conversation history."""
    start = perf_counter()

    def measured(result: AgentResult) -> AgentResult:
        return replace(result, latency_ms=round((perf_counter() - start) * 1000, 1),
                       error=result.answer if result.status == "error" else "")

    question = question.strip()
    if not 1 <= len(question) <= MAX_QUESTION_LENGTH:
        return measured(AgentResult(
            f"Enter a question between 1 and {MAX_QUESTION_LENGTH:,} characters.", "error",
        ))
    if PRIVATE_INPUT.search(question):
        return measured(AgentResult(
            "Remove the email address or identification number before submitting.", "error",
        ))
    try:
        settings = settings or load_settings()
        runtime = create_runtime(settings) if runtime is None else runtime
        messages = []
        for previous_question, previous_answer in (history or [])[-3:]:
            if PRIVATE_INPUT.search(previous_question) or PRIVATE_INPUT.search(previous_answer):
                continue
            messages.extend([
                HumanMessage(content=previous_question[:MAX_QUESTION_LENGTH]),
                AIMessage(content=previous_answer[:2000]),
            ])
        state = runtime.invoke(
            {
                "question": question, "history_count": len(messages), "rounds": 0,
                "messages": [*messages, HumanMessage(content=question)],
            },
            config={"recursion_limit": 2 * settings.max_tool_rounds + 4, "max_concurrency": 1},
        )
        return measured(state["result"])
    except ServiceError as error:
        return measured(AgentResult(str(error), "error"))
    except GraphRecursionError:
        return measured(AgentResult("The agent reached its execution limit.", "error"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="A public, non-sensitive question")
    args = parser.parse_args()
    result = run_agent(args.question)
    print(json.dumps(asdict(result), indent=2))
    if result.status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
