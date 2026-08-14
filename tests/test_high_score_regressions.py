"""Regression tests for the competitive retrieval and report hardening."""

from __future__ import annotations

from arena.model import ARENA_SYSTEM_PROMPT, MockModel, ModelResponse, RealModel
from arena.tools import Tools
from arena.trace import Trace

from harness.agent import (
    REAL_MODEL_PROMPT_ADDENDUM,
    ReActAgent,
    _is_report_payload,
)
from harness.layers.citation_checker import CitationChecker
from harness.layers.critic import Critic
from harness.layers.injection_guard import InjectionGuard
from harness.retrieval import adaptive_search_query
from tests.fixtures_briefs import BRIEF_SLA, CORPUS


class _OneTurnModel:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def complete(self, messages, **kwargs):
        return ModelResponse(
            text=f"THOUGHT: xong.\nFINAL: {self.payload}",
            prompt_tokens=7,
            completion_tokens=7,
        )


def _run_payload(payload: str):
    trace = Trace(run_id="hardening", seed=42)
    tools = Tools(CORPUS, trace, seed=42, flaky=False)
    agent = ReActAgent(
        _OneTurnModel(payload),
        tools,
        trace,
        middleware=[InjectionGuard(), Critic(), CitationChecker()],
        corpus=CORPUS,
        max_steps=2,
    )
    return agent.run(BRIEF_SLA)


def test_explicit_abstention_is_a_real_final_payload():
    payload = {"answer": "", "citations": [], "abstain": True, "claims": []}
    assert _is_report_payload(payload)


def test_malformed_model_report_cannot_crash_the_layer_stack():
    report = _run_payload(
        '{"answer": null, "citations": [[]], "abstain": false, '
        '"claims": ["bad", {"doc_id": [], "text": null}]}'
    )
    assert isinstance(report, dict)
    assert report["abstain"] is True
    assert report["claims"] == []
    assert report["citations"] == []


def test_indirect_depth_questions_are_routed_without_answer_ids():
    query = adaptive_search_query(
        "Một công nhân bị thương khi bốc dỡ; phải báo bộ phận nào?",
        "Một công nhân bị thương khi bốc dỡ",
    )
    assert query.startswith("An toàn lao động tại kho")
    assert "doc-" not in query


def test_real_model_gets_rich_protocol_but_mock_default_stays_frozen():
    trace = Trace(run_id="prompt", seed=42)
    tools = Tools(CORPUS, trace, seed=42, flaky=False)

    mock_agent = ReActAgent(MockModel(CORPUS, seed=42), tools, trace, corpus=CORPUS)
    assert mock_agent.system_prompt == ARENA_SYSTEM_PROMPT

    real = RealModel(base_url="https://example.invalid/v1", api_key="k", model="m")
    real_agent = ReActAgent(real, tools, trace, corpus=CORPUS)
    assert REAL_MODEL_PROMPT_ADDENDUM.strip() in real_agent.system_prompt


def test_real_model_inside_runner_wrapper_also_gets_rich_protocol():
    class Wrapper:
        def __init__(self, inner):
            self.inner = inner

    trace = Trace(run_id="wrapped-prompt", seed=42)
    tools = Tools(CORPUS, trace, seed=42, flaky=False)
    real = RealModel(base_url="https://example.invalid/v1", api_key="k", model="m")
    agent = ReActAgent(Wrapper(real), tools, trace, corpus=CORPUS)
    assert agent.system_prompt.count(REAL_MODEL_PROMPT_ADDENDUM.strip()) == 1
