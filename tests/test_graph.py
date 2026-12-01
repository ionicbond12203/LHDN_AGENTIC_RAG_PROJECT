import json
from functools import partial

import httpx
import pytest
from groq import RateLimitError
from langchain_core.messages import AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.agent import create_runtime, run_agent
from src.config import ServiceError, Settings
from src.evidence import Evidence
from src.graph import build_graph

LOCAL = Evidence(
    "L-" + "a" * 20, "local", "Test fixture", "https://www.hasil.gov.my/test.pdf#page=7",
    "Fixture content for verifying graph routing.", page=7,
)
WEB = Evidence(
    "W-" + "b" * 20, "web", "Test fixture", "https://www.hasil.gov.my/test",
    "Fixture content for verifying web citation routing.",
)


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def bind_tools(self, tools, tool_choice=None):
        assert len(tools) == 4
        return self

    def invoke(self, messages):
        self.inputs.append(messages)
        return next(self.responses)


def tool_call(name, call_id="test-call", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def final(kind, answer=""):
    return AIMessage(content=json.dumps({"kind": kind, "answer": answer}))


def run(model, question="Explain the public ruling", settings=Settings(), history=None):
    return run_agent(question, history, settings=settings, runtime=build_graph(settings, model))


def test_tool_node_matches_ids_and_returns_real_calculation():
    call = tool_call("calculate_total", "test-calc", amounts=["1200.50", "350.25"])
    model = ScriptedModel(call, final("utility"))
    result = run(model, "Calculate the sum of RM 1200.50 and RM 350.25")
    response = model.inputs[1][-1]
    assert isinstance(response, ToolMessage) and response.tool_call_id == call.tool_calls[0]["id"]
    assert response.text == result.answer == "RM 1550.75"
    assert result.status == "answered" and result.latency_ms is not None
    assert result.tool_calls[0].arguments == {"amounts": "[redacted]"}
    print(f"AIMessage.tool_calls = [{call.tool_calls[0]['name']}({call.tool_calls[0]['id']})]")
    print(f"ToolMessage.tool_call_id = {response.tool_call_id}, status = {response.status}")


def test_cited_local_passage_and_history(monkeypatch):
    monkeypatch.setattr("src.tools.retrieve_documents", lambda *args, **kwargs: [LOCAL])
    model = ScriptedModel(tool_call("search_tax_documents", query="public ruling"),
                          final("tax", f"Supported statement [{LOCAL.id}]"))
    result = run(model, history=[("Earlier question", "Earlier response")])
    assert result.status == "answered" and result.sources == [LOCAL]
    assert result.tool_calls[0].arguments["query"] == "[redacted]"
    assert model.inputs[0][1].text == "Earlier question"


@pytest.mark.parametrize("answer", [
    f"Unknown source [L-{'c' * 20}]",
    f"Line one [{LOCAL.id}]\nUncited line.",
    f"Untrusted [link](https://example.com) [{LOCAL.id}]",
])
def test_bad_citations_are_rejected(monkeypatch, answer):
    monkeypatch.setattr("src.tools.retrieve_documents", lambda *args, **kwargs: [LOCAL])
    result = run(ScriptedModel(tool_call("search_tax_documents", query="rulings"), final("tax", answer)))
    assert result.status == "insufficient" and not result.sources


def test_no_evidence_cannot_pass_from_prior_turn():
    result = run(ScriptedModel(final("tax", f"Unsupported [{LOCAL.id}]")),
                 history=[("Earlier", f"Prior answer [{LOCAL.id}]")])
    assert result.status == "insufficient"


def test_current_question_requires_a_cited_web_source(monkeypatch):
    monkeypatch.setattr("src.tools.retrieve_documents", lambda *args, **kwargs: [LOCAL])
    monkeypatch.setattr("src.tools.search_official_web", lambda *args, **kwargs: [WEB])
    question = "What are the latest rules?"
    local = tool_call("search_tax_documents", query="current rules")
    assert run(ScriptedModel(local, final("tax", f"Only local [{LOCAL.id}]")), question).status == "insufficient"
    web = tool_call("web_search", query="current rules")
    result = run(ScriptedModel(web, final("current_tax", f"Recent source [{WEB.id}]")), question)
    assert result.status == "answered" and result.sources == [WEB]


def test_service_error_and_tool_limit():
    model = ScriptedModel(tool_call("web_search", query="current rules"), final("insufficient"))
    result = run(model)
    assert result.tool_calls[0].status == "error"
    assert "TAVILY_API_KEY" in result.tool_calls[0].summary
    repeated = ScriptedModel(tool_call("get_current_time", "one"), tool_call("get_current_time", "two"))
    result = run(repeated, settings=Settings(max_tool_rounds=1))
    assert result.status == "error"
    assert [trace.call_id for trace in result.tool_calls] == ["one"]


def test_research_budget_limits_repeated_searches(monkeypatch):
    monkeypatch.setattr("src.tools.retrieve_documents", lambda *args, **kwargs: [LOCAL])
    model = ScriptedModel(
        tool_call("search_tax_documents", "first", query="aggregate income"),
        tool_call("search_tax_documents", "second", query="chargeable income"),
        tool_call("search_tax_documents", "third", query="more"),
    )
    result = run(model)
    assert result.status == "error"
    assert [trace.call_id for trace in result.tool_calls] == ["first", "second"]


def test_groq_rate_limit_reports_retry_after_without_repeating_request():
    response = httpx.Response(
        429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        headers={"retry-after": "21"},
    )

    class RateLimitedModel(ScriptedModel):
        def invoke(self, messages):
            self.inputs.append(messages)
            raise RateLimitError("provider payload", response=response, body=None)

    model = RateLimitedModel()
    result = run(model)
    assert result.status == "error" and "21 seconds" in result.error
    assert "provider payload" not in result.error and len(model.inputs) == 1


def test_gemini_round_trip_runs_calculator_and_preserves_tool_message(monkeypatch):
    requests = []
    signature = "dGVzdA=="

    def respond(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "fixture-key"
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            part = {
                "functionCall": {"name": "calculate_total", "args": {"amounts": ["12.50", "3.25"]}},
                "thoughtSignature": signature,
            }
        else:
            part = {"text": '{"kind":"utility"}'}
        return httpx.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"},
        ]})

    local_client = partial(ChatGoogleGenerativeAI, client_args={"transport": httpx.MockTransport(respond)})
    monkeypatch.setattr("src.agent.ChatGoogleGenerativeAI", local_client)
    settings = Settings(llm_provider="gemini", gemini_api_key="fixture-key", max_tool_rounds=1)
    result = run_agent("Add RM 12.50 and RM 3.25.", settings=settings)

    assert result.status == "answered" and result.answer == "RM 15.75"
    assert len(requests) == 2
    assert result.tool_calls[0].name == "calculate_total"
    parts = [part for message in requests[1]["contents"] for part in message["parts"]]
    assert next(part for part in parts if "functionCall" in part)["thoughtSignature"] == signature
    assert next(part["functionResponse"] for part in parts if "functionResponse" in part)["name"] == "calculate_total"
    assert requests[1]["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"


def test_missing_cloud_key_and_privacy():
    with pytest.raises(ServiceError, match="GROQ_API_KEY"):
        create_runtime(Settings())
    result = run_agent("Use contact alice@example.com", settings=Settings())
    assert result.status == "error" and "alice" not in result.error
