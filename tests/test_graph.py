"""Routing logic of the LangGraph agent, with a scripted LLM."""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_graph
from agent.prompts import IDK
from core.config import Settings
from tests.fakes import ScriptedLLM, fake_retriever


class SpyRetriever:
    def __init__(self):
        self.inner = fake_retriever()
        self.config = self.inner.config
        self.queries: list[list[str]] = []

    def search(self, queries, config=None):
        self.queries.append(list(queries))
        return self.inner.search(queries, config)


def run(llm, message, thread="t1", retriever=None, settings=None):
    graph = build_graph(llm, retriever or fake_retriever(), InMemorySaver(), settings)
    cfg = {"configurable": {"thread_id": thread}}
    graph.invoke({"messages": [HumanMessage(message)]}, cfg)
    return graph.get_state(cfg).values


def test_smalltalk_bypasses_retrieval():
    llm, spy = ScriptedLLM(), SpyRetriever()
    out = run(llm, "hello there", retriever=spy)
    assert out["route"] == "smalltalk"
    assert out["answer"] == "Hello!"
    assert spy.queries == []  # no retrieval
    assert llm.calls == ["RouteDecision"]  # exactly one LLM call


def test_clarify_route_asks_a_question():
    out = run(ScriptedLLM(), "it broke")
    assert out["route"] == "clarify" and out["answer"].endswith("?")


def test_docs_route_answers_with_citations():
    llm = ScriptedLLM()
    out = run(llm, "how do I pause a graph with interrupt?")
    assert out["route"] == "docs"
    assert out["grounded"] is True
    assert "[1]" in out["answer"]
    assert out["citations"] and out["citations"][0]["n"] == 1
    assert llm.calls == ["RouteDecision", "GradeResult", "complete", "GroundingResult"]


def test_weak_retrieval_rewrites_once_then_refuses():
    llm, spy = ScriptedLLM(grade=lambda p: []), SpyRetriever()
    out = run(llm, "what is the airspeed of a swallow?", retriever=spy)
    assert len(spy.queries) == 2  # original + one rewrite
    assert spy.queries[1] == ["checkpointer thread persistence"]
    assert out["answer"] == IDK
    assert out["citations"] == []
    assert "complete" not in llm.calls  # never generated from irrelevant context


def test_ungrounded_answer_is_regenerated_then_refused():
    llm = ScriptedLLM(grounded=lambda p: False)
    out = run(llm, "how do checkpointers work?")
    assert llm.calls.count("complete") == 2  # one regeneration
    assert out["answer"] == IDK


def test_ungrounded_then_grounded_keeps_second_answer():
    verdicts = iter([False, True])
    answers = iter(["Wrong claim [1].", "Checkpointers save state [1]."])
    llm = ScriptedLLM(grounded=lambda p: next(verdicts), answer=lambda p: next(answers))
    out = run(llm, "how do checkpointers work?")
    assert out["answer"] == "Checkpointers save state [1]."


def test_query_rewrite_flag_off_uses_raw_question():
    spy = SpyRetriever()
    s = Settings(use_query_rewrite=False)
    run(ScriptedLLM(), "Tell me about checkpointers", retriever=spy, settings=s)
    assert spy.queries[0] == ["Tell me about checkpointers"]


def test_conversation_memory_persists_messages_across_turns():
    llm = ScriptedLLM()
    graph = build_graph(llm, fake_retriever(), InMemorySaver())
    cfg = {"configurable": {"thread_id": "mem"}}
    graph.invoke({"messages": [HumanMessage("hello")]}, cfg)
    graph.invoke({"messages": [HumanMessage("how do I use interrupt?")]}, cfg)
    msgs = graph.get_state(cfg).values["messages"]
    assert [m.type for m in msgs] == ["human", "ai", "human", "ai"]


def test_rewrite_keeps_original_question_and_sub_queries():
    from agent.state import RouteDecision

    def route(prompt):
        return RouteDecision(
            route="docs",
            reason="multi-part",
            search_query="SqliteSaver checkpointer persistence",
            sub_queries=["interrupt resume Command"],
        )

    spy = SpyRetriever()
    run(ScriptedLLM(route=route), "how do I save state and resume?", retriever=spy)
    assert spy.queries[0] == [
        "how do I save state and resume?",
        "SqliteSaver checkpointer persistence",
        "interrupt resume Command",
    ]
