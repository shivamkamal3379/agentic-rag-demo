"""Human-in-the-loop: create_ticket must pause for confirmation and only then write."""

import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent.graph import build_graph, sqlite_checkpointer
from agent.tools import TicketArgs, create_ticket
from core.config import Settings
from tests.fakes import ScriptedLLM, fake_retriever


@pytest.fixture
def env(tmp_path, monkeypatch):
    tickets = tmp_path / "tickets.jsonl"
    monkeypatch.setattr("agent.tools.get_settings", lambda: Settings(tickets_path=tickets))
    return tmp_path, tickets


def start(graph, thread="hitl"):
    cfg = {"configurable": {"thread_id": thread}}
    graph.invoke({"messages": [HumanMessage("please open a ticket: search is slow")]}, cfg)
    return cfg


def test_ticket_waits_for_confirmation_and_writes_nothing(env):
    tmp, tickets = env
    graph = build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(tmp / "cp.sqlite"))
    cfg = start(graph)
    snap = graph.get_state(cfg)
    assert snap.next == ("tool_executor",)
    payload = snap.interrupts[0].value
    assert payload["tool"] == "create_ticket" and payload["args"]["priority"] == "high"
    assert not tickets.exists()  # nothing happened yet
    assert not snap.values.get("answer")  # and the agent claims nothing


def test_approve_writes_ticket_and_reports_its_id(env):
    tmp, tickets = env
    graph = build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(tmp / "cp.sqlite"))
    cfg = start(graph)
    graph.invoke(Command(resume={"approved": True}), cfg)
    saved = [json.loads(line) for line in tickets.read_text().splitlines()]
    assert len(saved) == 1
    answer = graph.get_state(cfg).values["answer"]
    assert saved[0]["id"] in answer and "created" in answer


def test_reject_writes_nothing(env):
    tmp, tickets = env
    graph = build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(tmp / "cp.sqlite"))
    cfg = start(graph)
    graph.invoke(Command(resume={"approved": False}), cfg)
    assert not tickets.exists()
    assert "did not create" in graph.get_state(cfg).values["answer"]


def test_pending_confirmation_survives_restart(env):
    tmp, tickets = env
    db = tmp / "cp.sqlite"
    start(build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(db)))
    # "restart": brand-new graph + checkpointer on the same SQLite file
    graph2 = build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(db))
    cfg = {"configurable": {"thread_id": "hitl"}}
    assert graph2.get_state(cfg).interrupts
    graph2.invoke(Command(resume={"approved": True}), cfg)
    assert len(tickets.read_text().splitlines()) == 1


def test_failed_write_is_not_reported_as_success(env, monkeypatch):
    tmp, _ = env
    monkeypatch.setattr(
        "agent.tools.get_settings", lambda: Settings(tickets_path=tmp)  # a directory: open() fails
    )
    graph = build_graph(ScriptedLLM(), fake_retriever(), sqlite_checkpointer(tmp / "cp.sqlite"))
    cfg = start(graph)
    graph.invoke(Command(resume={"approved": True}), cfg)
    out = graph.get_state(cfg).values
    assert out["tool_result"]["ok"] is False
    assert "couldn't create" in out["answer"] and "created:" not in out["answer"]


def test_create_ticket_is_idempotent(tmp_path):
    path = tmp_path / "t.jsonl"
    args = TicketArgs(title="x", description="y")
    a = create_ticket(args, idempotency_key="k1", path=path)
    b = create_ticket(args, idempotency_key="k1", path=path)
    assert a.ok and b.ok and a.data["id"] == b.data["id"] and b.data["duplicate"]
    assert len(path.read_text().splitlines()) == 1
