"""Minimal chat page for demos: citations + the human-in-the-loop confirm buttons.

make serve   # API on :8000
make ui      # this page on :8501
"""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="agentic-rag-demo", page_icon="📚")
st.title("LangGraph docs assistant")
st.caption(
    "Hybrid retrieval + rerank, grounded answers with citations, confirm-before-action tools."
)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []
    st.session_state.pending = None


def call(path: str, payload: dict) -> dict:
    r = httpx.post(f"{API}{path}", json={**payload, "stream": False}, timeout=180)
    r.raise_for_status()
    return r.json()


def render(resp: dict) -> None:
    if resp["status"] == "awaiting_confirmation":
        st.session_state.pending = resp["pending_action"]
        return
    st.session_state.pending = None
    st.session_state.history.append(("assistant", resp["answer"], resp.get("citations", []), resp))


with st.sidebar:
    st.write(f"Thread: `{st.session_state.thread_id}`")
    if st.button("New conversation"):
        st.session_state.clear()
        st.rerun()

for role, text, cites, meta in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)
        if cites:
            st.markdown("**Sources**")
            for c in cites:
                st.markdown(f"[{c['n']}] [{c['section']}]({c['url']})")
        if meta:
            u = meta["usage"]
            st.caption(
                f"route: {meta['route']} · {meta['latency_ms'] / 1000:.1f}s · "
                f"{u['llm_calls']} LLM calls · ${u['cost_usd']:.5f}"
            )

if st.session_state.pending:
    p = st.session_state.pending
    with st.chat_message("assistant"):
        st.warning(p["message"])
        st.json(p["args"])
        c1, c2 = st.columns(2)
        if c1.button("Confirm", type="primary"):
            render(
                call("/chat/confirm", {"thread_id": st.session_state.thread_id, "approved": True})
            )
            st.rerun()
        if c2.button("Cancel"):
            render(
                call("/chat/confirm", {"thread_id": st.session_state.thread_id, "approved": False})
            )
            st.rerun()
elif prompt := st.chat_input("Ask about LangGraph / LangChain, or ask me to open a ticket"):
    st.session_state.history.append(("user", prompt, [], None))
    with st.spinner("Thinking..."):
        render(call("/chat", {"thread_id": st.session_state.thread_id, "message": prompt}))
    st.rerun()
