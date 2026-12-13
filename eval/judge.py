"""LLM-as-judge with a fixed rubric. Temperature 0, structured output, one call per answer."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from core.llm import LLMClient

JUDGE_SYSTEM = """You are a strict evaluator of a documentation assistant. Score the ANSWER on two \
independent criteria using the rubric. Judge only what is written; do not reward length.

faithfulness (is every claim in the ANSWER supported by the RETRIEVED CONTEXT?):
  1.0 = every factual claim is supported by the context
  0.5 = mostly supported, one minor unsupported detail
  0.0 = contains a significant claim not supported by (or contradicting) the context
  An answer that says it doesn't know is faithful (1.0).

relevance (does the ANSWER correctly address the QUESTION, compared with the REFERENCE ANSWER?):
  1.0 = answers the question and agrees with the reference on the key facts
  0.5 = partially answers: misses a key part, or is vague where the reference is specific
  0.0 = does not answer, answers a different question, or contradicts the reference
  If the answer says "I don't know", relevance is 0.0.

Give a one-sentence rationale."""


class Verdict(BaseModel):
    faithfulness: float = Field(description="0.0, 0.5 or 1.0")
    relevance: float = Field(description="0.0, 0.5 or 1.0")
    rationale: str


def judge(llm: LLMClient, question: str, reference: str, context: str, answer: str) -> Verdict:
    msg = (
        f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\n"
        f"RETRIEVED CONTEXT:\n{context or '(none)'}\n\nANSWER:\n{answer}"
    )
    v = llm.structured(Verdict, [SystemMessage(JUDGE_SYSTEM), HumanMessage(msg)])
    snap = lambda x: min((0.0, 0.5, 1.0), key=lambda t: abs(t - float(x)))  # noqa: E731
    v.faithfulness, v.relevance = snap(v.faithfulness), snap(v.relevance)
    return v
