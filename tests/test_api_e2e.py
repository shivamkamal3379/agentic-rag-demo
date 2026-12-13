"""End-to-end through FastAPI with a mocked LLM: chat, SSE streaming, confirm flow, memory."""

import json

import pytest
from fastapi.testclient import TestClient

from agent.graph import build_graph, sqlite_checkpointer
from api.main import create_app
from api.service import ChatService
from core.config import Settings
from tests.fakes import ScriptedLLM, fake_retriever


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agent.tools.get_settings", lambda: Settings(tickets_path=tmp_path / "tickets.jsonl")
    )
    graph = build_graph(
        ScriptedLLM(), fake_retriever(), sqlite_checkpointer(tmp_path / "cp.sqlite")
    )
    app = create_app(ChatService(graph, "fake-model"), health={"chunks": 3, "points": 3})
    with TestClient(app) as c:
        c.tmp = tmp_path
        yield c


def parse_sse(text: str) -> list[tuple[str, str]]:
    events, kind = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            kind = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and kind:
            events.append((kind, line.split(":", 1)[1].strip()))
    return events


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_chat_json_answer_with_citations(client):
    r = client.post(
        "/chat", json={"thread_id": "a", "message": "how do I use interrupt?", "stream": False}
    )
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "completed" and body["route"] == "docs"
    assert body["citations"][0]["url"].startswith("https://")
    assert body["latency_ms"] > 0


def test_chat_sse_stream_emits_steps_and_result(client):
    r = client.post("/chat", json={"thread_id": "s", "message": "how do I use interrupt?"})
    events = parse_sse(r.text)
    kinds = [k for k, _ in events]
    assert "step" in kinds and kinds[-1] == "result"
    steps = [json.loads(d) for k, d in events if k == "step"]
    assert steps[:3] == ["router", "retrieve", "grade_documents"]
    result = json.loads(events[-1][1])
    assert result["answer"].endswith("[1].")


def test_confirm_flow_over_http(client):
    r = client.post(
        "/chat", json={"thread_id": "h", "message": "open a ticket please", "stream": False}
    )
    body = r.json()
    assert body["status"] == "awaiting_confirmation"
    assert body["pending_action"]["tool"] == "create_ticket"
    assert body["answer"] is None

    # new messages are refused until the pending action is resolved
    assert (
        client.post("/chat", json={"thread_id": "h", "message": "hi", "stream": False}).status_code
        == 409
    )

    r = client.post("/chat/confirm", json={"thread_id": "h", "approved": True})
    done = r.json()
    assert done["status"] == "completed" and "TCK-" in done["answer"]
    assert (client.tmp / "tickets.jsonl").exists()

    # nothing left to confirm
    assert (
        client.post("/chat/confirm", json={"thread_id": "h", "approved": True}).status_code == 409
    )


def test_thread_history(client):
    client.post("/chat", json={"thread_id": "m", "message": "hello", "stream": False})
    r = client.get("/threads/m").json()
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"]


def test_validation_error(client):
    assert client.post("/chat", json={"thread_id": "", "message": "x"}).status_code == 422
