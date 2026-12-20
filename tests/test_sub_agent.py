from __future__ import annotations

import uuid
from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

import trellar
from trellar._sub_agent import SUB_AGENT_METADATA_KEY, read_sub_agent
from trellar.callbacks.langchain.langchain_callback import _LangchainAgentCallback
from trellar.callbacks.langchain.single_langchain_callback import _LangchainSingleCallCallback


class TestSubAgentHelper:
    def test_returns_metadata_config(self):
        assert trellar.sub_agent("planner") == {"metadata": {SUB_AGENT_METADATA_KEY: "planner"}}

    @pytest.mark.parametrize("name", ["a", "research-agent", "support_bot.v2", "A" * 64])
    def test_accepts_valid_names(self, name):
        assert trellar.sub_agent(name)["metadata"][SUB_AGENT_METADATA_KEY] == name

    @pytest.mark.parametrize("name", ["", "has space", "bad/char", "A" * 65, "emoji-\u2603"])
    def test_rejects_invalid_names(self, name):
        with pytest.raises(ValueError):
            trellar.sub_agent(name)

    @pytest.mark.parametrize("name", [None, 5, b"planner"])
    def test_rejects_non_string(self, name):
        with pytest.raises(TypeError):
            trellar.sub_agent(name)  # type: ignore[arg-type]

    def test_is_exported(self):
        assert "sub_agent" in trellar.__all__


class TestReadSubAgent:
    def test_reads_label(self):
        assert read_sub_agent({SUB_AGENT_METADATA_KEY: "planner"}) == "planner"

    @pytest.mark.parametrize("metadata", [None, {}, {"other": 1}, {SUB_AGENT_METADATA_KEY: ""},
                                           {SUB_AGENT_METADATA_KEY: 3}, "not-a-mapping"])
    def test_absent_or_invalid_is_none(self, metadata):
        assert read_sub_agent(metadata) is None


class TestCallbackStampsLabel:
    def test_chat_model_start_with_label(self, active_handler):
        active_handler.on_chat_model_start(
            {"kwargs": {"model": "m"}}, [[HumanMessage(content="hi")]],
            run_id=uuid.uuid4(), parent_run_id=None,
            metadata=trellar.sub_agent("planner")["metadata"],
        )
        assert active_handler.events[-1]["sub_agent_name"] == "planner"

    def test_chat_model_start_without_label(self, active_handler):
        active_handler.on_chat_model_start(
            {"kwargs": {"model": "m"}}, [[HumanMessage(content="hi")]],
            run_id=uuid.uuid4(), parent_run_id=None,
            metadata={"langgraph_node": "planner_node"},
        )
        assert active_handler.events[-1]["sub_agent_name"] is None

    def test_chat_model_start_without_metadata_kwarg(self, active_handler):
        active_handler.on_chat_model_start(
            {"kwargs": {"model": "m"}}, [[HumanMessage(content="hi")]],
            run_id=uuid.uuid4(), parent_run_id=None,
        )
        assert active_handler.events[-1]["sub_agent_name"] is None

    def test_llm_start_with_label(self, active_handler):
        active_handler.on_llm_start(
            {"kwargs": {"model": "m"}}, ["hi"],
            run_id=uuid.uuid4(), parent_run_id=None,
            metadata=trellar.sub_agent("writer")["metadata"],
        )
        assert active_handler.events[-1]["sub_agent_name"] == "writer"

    def test_single_call_callback_inherits_label(self):
        handler = _LangchainSingleCallCallback(agent_name="single")
        handler.on_chat_model_start(
            {"kwargs": {"model": "m"}}, [[HumanMessage(content="hi")]],
            run_id=uuid.uuid4(), parent_run_id=None,
            metadata=trellar.sub_agent("classifier")["metadata"],
        )
        assert handler.events[-1]["sub_agent_name"] == "classifier"


class _State(TypedDict):
    text: str


class TestLangGraphPropagation:
    """Real LangGraph + fake chat model: the label arrives while the graph's callbacks
    are still inherited, even though the node passes only a metadata config."""

    @staticmethod
    def _run(node_fn) -> _LangchainAgentCallback:
        # langgraph is a test-only extra (Python 3.10+); skip rather than fail without it.
        graph_module = pytest.importorskip("langgraph.graph")
        builder = graph_module.StateGraph(_State)
        builder.add_node("node", node_fn)
        builder.add_edge(graph_module.START, "node")
        builder.add_edge("node", graph_module.END)
        handler = _LangchainAgentCallback(agent_name="graph-agent")
        builder.compile().invoke({"text": "hi"}, config={"callbacks": [handler]})
        return handler

    @staticmethod
    def _llm_starts(handler: _LangchainAgentCallback) -> list[dict[str, Any]]:
        return [e for e in handler.events if e["event"] == "on_chat_model_start"]

    def test_per_call_config_label(self, post_mock):
        llm = FakeListChatModel(responses=["ok"])

        def node(state: _State) -> _State:
            llm.invoke("hello", config=trellar.sub_agent("planner"))
            return state

        handler = self._run(node)
        (start,) = self._llm_starts(handler)
        assert start["sub_agent_name"] == "planner"

    def test_with_config_binding_and_innermost_wins(self, post_mock):
        planner = FakeListChatModel(responses=["a"]).with_config(trellar.sub_agent("planner"))
        writer = FakeListChatModel(responses=["b"]).with_config(trellar.sub_agent("writer"))
        unlabeled = FakeListChatModel(responses=["c"])

        def node(state: _State) -> _State:
            planner.invoke("one")
            writer.invoke("two")
            unlabeled.invoke("three")
            return state

        handler = self._run(node)
        assert [e["sub_agent_name"] for e in self._llm_starts(handler)] == ["planner", "writer", None]
