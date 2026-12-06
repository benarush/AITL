from __future__ import annotations

import functools
import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Optional, TYPE_CHECKING

import requests

from . import settings
from ._context import _current_callback
from ._tags import Tags, check_tags

if TYPE_CHECKING:
    from .callbacks.langchain.langchain_callback import _LangchainAgentCallback
    from .callbacks.langchain.single_langchain_callback import _LangchainSingleCallCallback
    from .callbacks.strands.strands_callback import _StrandsAgentCallback, _StrandsSingleCallCallback

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Finding:
    """One thing Trellar found wrong in the run, reported by one evaluator.

    ``domain`` ("security", "planning", ...) and ``vectors`` (e.g. "DATA_LEAK") are plain
    strings on purpose: a newer backend can add domains or vectors without breaking this SDK.
    """

    domain: str
    node_name: Optional[str]  # None = about the run as a whole, not one agent/tool
    vectors: tuple[str, ...]
    explanation: str


@dataclass(frozen=True)
class AgentLoopResult:
    explanation: str  # short summary of the run
    # "clear" (nothing found), "critical" (something found) or "pending"
    # (observability call: the evaluation is queued, not ready yet).
    status: str
    decision_identifier: str
    # A rule you configured says the run must halt (see ``NetworkHaltedError``).
    # Independent of ``status``: a run can be critical without a halt.
    should_stop_network: bool
    findings: tuple[Finding, ...] = ()  # the evidence; empty unless status is "critical"

    @property
    def is_critical(self) -> bool:
        return self.status == "critical"

    @property
    def is_pending(self) -> bool:
        return self.status == "pending"

    def has_finding(self, domain: str) -> bool:
        return any(finding.domain == domain for finding in self.findings)

    @property
    def found_security_issue(self) -> bool:
        return self.has_finding("security")

    @property
    def found_planning_issue(self) -> bool:
        return self.has_finding("planning")


def _parse_findings(raw_findings: list[dict]) -> tuple[Finding, ...]:
    """Build ``Finding`` objects from the response; unknown keys are ignored."""
    return tuple(
        Finding(
            domain=raw["domain"],
            node_name=raw.get("node_name"),
            vectors=tuple(raw.get("vectors", ())),
            explanation=raw.get("explanation", ""),
        )
        for raw in raw_findings
    )


class ObservabilityMode(str, Enum):
    """Controls whether the Trellar agent auto-triggers ``evaluate_confidence()`` when
    the graph's root run finishes (i.e. ``graph.invoke()`` is about to return).

    * ``ALWAYS``           — always auto-call at the end of the run.
    * ``IF_NOT_EVALUATED``  — auto-call at the end only if
      ``evaluate_confidence()`` was not already successfully called anywhere
      during the run.
    * ``NONE``             — never auto-call (default; current behavior).

    Errors raised by an auto-triggered call are caught and logged, never
    propagated out of ``graph.invoke()``.
    """

    ALWAYS = "always"
    IF_NOT_EVALUATED = "if_not_evaluated"
    NONE = "none"


class NetworkHaltedError(Exception):
    """Raised when the Trellar backend signals the agent network must stop."""

    def __init__(
        self,
        explanation: str,
        status: str,
        decision_identifier: str,
        findings: tuple[Finding, ...] = (),
    ):
        self.explanation = explanation
        self.status = status
        self.decision_identifier = decision_identifier
        self.findings = findings
        super().__init__(
            f"Trellar halted the agent network (decision_identifier={decision_identifier}): {explanation}"
        )


def trellar_langchain_agent(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.NONE,
    tags: Optional[Tags] = None,
) -> "_LangchainAgentCallback":
    """Create a callback handler that identifies this graph to the Trellar backend.

    ``agent_name`` must be a stable, unique name for this agent graph within
    your repository (e.g. ``'research-agent'``, ``'support-bot'``). The backend
    uses it to look up and maintain the graph's network profile across runs.
    Different graphs in the same repo must use different names.

    Usage::

        trellar_agent = trellar_langchain_agent("research-agent")

        def confidence_gate(state):
            result = evaluate_confidence()
            ...

        graph.invoke(input, config={"callbacks": [trellar_agent]})

    ``evaluate_confidence()`` must be called from inside a graph node, while
    the run is still in progress — not after ``graph.invoke()`` returns. The
    callback handler is released as soon as the root run ends, so a call made
    after ``invoke()`` returns will raise ``ValueError``.

    Args:
        agent_name: Unique, stable name for this agent graph.
        observability_mode: Controls whether ``evaluate_confidence()`` is
            auto-triggered when the graph run finishes. See
            :class:`ObservabilityMode`. Defaults to ``ObservabilityMode.NONE``
            (no auto-trigger, current behavior).
        tags: Optional flat dict of labels attached to every decision record this
            agent produces, e.g. ``{"customer_id": 5, "topic": "billing"}``.
            Every value is converted with ``str()`` (``bool`` becomes ``"true"`` /
            ``"false"``), so pass values whose ``str()`` is the form you want stored.
            At most 20 tags; keys 1-64 chars of ``A-Za-z0-9_.-``, values up to 200 chars.
            Per-call tags can be added in :func:`evaluate_confidence`.

    Returns:
        An internal callback handler bound to the given agent name.
    """
    from .callbacks.langchain.langchain_callback import _LangchainAgentCallback
    return _LangchainAgentCallback(
        agent_name=agent_name, observability_mode=observability_mode, tags=tags
    )


def trellar_langchain_single_call(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.ALWAYS,
    tags: Optional[Tags] = None,
) -> "_LangchainSingleCallCallback":
    """Create a callback handler for a single bare LLM call (no LangGraph/chain wrapper).

    Use this instead of :func:`trellar_langchain_agent` when you are calling a chat
    model directly (e.g. ``llm.invoke(...)``) rather than invoking a graph or
    an agent built with ``create_react_agent`` (which is itself a compiled
    graph, and already works with :func:`trellar_langchain_agent`).

    A bare ``llm.invoke()`` call has no node to call ``evaluate_confidence()``
    from mid-run, and the callback handler is released as soon as the call
    finishes — so a manual call is never supported here. The evaluation is
    therefore triggered automatically (``ObservabilityMode.ALWAYS`` is the default
    here). Read the result off the Trellar agent::

        trellar_agent = trellar_langchain_single_call("single-llm-call")
        llm.invoke(messages, config={"callbacks": [trellar_agent]})
        result = trellar_agent.trellar_evaluate_result

    Args:
        agent_name: Unique, stable name for this agent within your repository.
        observability_mode: Controls whether ``evaluate_confidence()`` is
            auto-triggered when the LLM call finishes. See
            :class:`ObservabilityMode`. Defaults to ``ObservabilityMode.ALWAYS``
            (pass ``NONE`` to record without evaluating).
        tags: Optional flat dict of labels for the decision record. See
            :func:`trellar_langchain_agent`.

    Returns:
        An internal callback handler bound to the given agent name. Exposes
        ``trellar_evaluate_result``/``trellar_evaluate_error`` for reading the outcome of an
        auto-triggered evaluation.
    """
    from .callbacks.langchain.single_langchain_callback import _LangchainSingleCallCallback
    return _LangchainSingleCallCallback(
        agent_name=agent_name, observability_mode=observability_mode, tags=tags
    )


def trellar_strands_agent(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.NONE,
    tags: Optional[Tags] = None,
) -> "_StrandsAgentCallback":
    """Create a hook provider that identifies a Strands Agents network to Trellar.

    Requires ``pip install "trellar[strands]"``. Register the Trellar agent on the
    Graph/Swarm (so the whole run is one trace); every node's Agent is bound
    automatically::

        trellar_agent = trellar_strands_agent("research-agent")

        agent = Agent(name="searcher")
        graph = GraphBuilder()...set_hook_providers([trellar_agent]).build()

    A standalone Agent (no Graph) needs ``Agent(name=..., hooks=[trellar_agent])``.

    Give every agent a stable ``name``: it is how the backend tells agents apart.
    As with :func:`trellar_langchain_agent`, call :func:`evaluate_confidence` from inside
    the run (e.g. a graph node or a tool), not after it returns.

    Args:
        agent_name: Unique, stable name for this agent network.
        observability_mode: See :class:`ObservabilityMode`.
        tags: Optional flat dict of labels for the decision record. See
            :func:`trellar_langchain_agent`.
    """
    from .callbacks.strands.strands_callback import _StrandsAgentCallback
    return _StrandsAgentCallback(
        agent_name=agent_name, observability_mode=observability_mode, tags=tags
    )


def trellar_strands_single_call(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.ALWAYS,
    tags: Optional[Tags] = None,
) -> "_StrandsSingleCallCallback":
    """Create a hook provider for one Strands Agent called once (no Graph/Swarm).

    Requires ``pip install "trellar[strands]"``. The run is over when the call
    returns, so a manual :func:`evaluate_confidence` is not possible; the run is
    therefore evaluated automatically (``ObservabilityMode.ALWAYS`` is the default
    here). Read the outcome off the Trellar agent::

        trellar_agent = trellar_strands_single_call("faq-agent")
        agent = Agent(name="faq", hooks=[trellar_agent])
        agent("What time does the office open?")
        result = trellar_agent.trellar_evaluate_result

    Requests are marked ``single_call: true`` in the payload. Not covered:
    ``agent.structured_output()`` and calling a Strands ``Model`` directly
    (Strands fires no model-call hooks for them).

    Args:
        agent_name: Unique, stable name for this agent.
        observability_mode: See :class:`ObservabilityMode`. Defaults to ``ALWAYS``
            (pass ``NONE`` to record without evaluating).
        tags: Optional flat dict of labels for the decision record. See
            :func:`trellar_langchain_agent`.
    """
    from .callbacks.strands.strands_callback import _StrandsSingleCallCallback
    return _StrandsSingleCallCallback(
        agent_name=agent_name, observability_mode=observability_mode, tags=tags
    )


def _deprecated_alias(old_name: str, new_func):
    """Build a deprecated alias that warns and forwards to ``new_func``."""

    @functools.wraps(new_func)
    def alias(*args, **kwargs):
        warnings.warn(
            f"{old_name}() is deprecated and will be removed in a future release; "
            f"use {new_func.__name__}() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return new_func(*args, **kwargs)

    alias.__name__ = old_name
    alias.__qualname__ = old_name
    alias.__doc__ = f"Deprecated alias of :func:`{new_func.__name__}`."
    return alias


get_agent_guard = _deprecated_alias("get_agent_guard", trellar_langchain_agent)
get_single_call_guard = _deprecated_alias("get_single_call_guard", trellar_langchain_single_call)
get_strands_guard = _deprecated_alias("get_strands_guard", trellar_strands_agent)
get_strands_single_call_guard = _deprecated_alias(
    "get_strands_single_call_guard", trellar_strands_single_call
)


def evaluate_confidence(
    *,
    api_key: Optional[str] = None,
    timeout: float = 30.0,
    tags: Optional[Tags] = None,
    _observability_call: bool = False,
) -> AgentLoopResult:
    """Call the Trellar backend to evaluate the run so far.

    ``context``, ``trace_id``, and ``agent_name`` are all resolved automatically
    from the active Trellar agent created by :func:`trellar_langchain_agent` — no manual wiring needed.
    Must be called from inside a graph node while the run is still in progress,
    not after ``graph.invoke()`` returns::

        trellar_agent = trellar_langchain_agent("research-agent")

        def confidence_gate(state):
            result = evaluate_confidence()
            ...

        graph.invoke(input, config={"callbacks": [trellar_agent]})

    Args:
        api_key:  Bearer token for authentication.
                  Defaults to the ``TRELLAR_API_KEY`` env var.
        timeout:  HTTP request timeout in seconds (default 30).
        tags:     Optional flat dict of labels for this call, merged on top of the
                  tags given when the Trellar agent was created (same key: this
                  call wins). E.g. ``evaluate_confidence(tags={"customer_id": 5})``.
        _observability_call: Internal — set by the Trellar agent's auto-trigger
                  (see ``ObservabilityMode``) to mark the request as
                  automatic rather than a manual call. Not for external use.

    Returns:
        :class:`AgentLoopResult` with ``status`` ("clear" / "critical" / "pending"),
        a short ``explanation`` and the ``findings`` behind a critical run.

    Raises:
        requests.HTTPError: On non-2xx responses.
        ValueError: When the callback handler, trace_id, or api_key cannot be resolved.
        NetworkHaltedError: When the backend signals that the agent network must stop.
    """
    callback = _current_callback.get()

    if callback is None:
        raise ValueError(
            "No active callback handler found. Use trellar_langchain_agent() to create one "
            "and pass it to graph.invoke() before calling evaluate_confidence()."
        )

    if not callback.trace_id:
        raise ValueError(
            "trace_id could not be resolved. Make sure trellar_langchain_agent() is passed to "
            "graph.invoke() before calling evaluate_confidence()."
        )
    resolved_trace_id = str(callback.trace_id)

    base_url = settings.DEFAULT_ENDPOINT.rstrip("/")
    key = api_key or settings.get_env_api_key()
    if not key:
        raise ValueError(
            "api_key must be provided or set via "
            f"{settings.ENV_TRELLAR_API_KEY} environment variable."
        )

    merged_tags = {**(getattr(callback, "tags", None) or {}), **check_tags(tags)}

    url = f"{base_url}/agent-gateway/v1/agent-loop"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "context": callback.events,
        "trace_id": resolved_trace_id,
        "agent_name": callback.agent_name,
        "observability_call": _observability_call,
        "single_call": getattr(callback, "is_single_call", False),
        # Wall time from the root run's start until now: the full run when
        # auto-evaluated at the end, "so far" for a manual mid-run call.
        "total_duration_seconds": callback.total_duration_seconds(),
        # One entry per distinct toolset bound during this run, keyed by a
        # content hash (not the model name) so the backend can correlate it
        # back to the exact SubAgent that declared it — see
        # _LangchainAgentCallback.available_tools / _hash_tools.
        "available_tools": [
            {"tools_hash": tools_hash, "tools": tools}
            for tools_hash, tools in callback.available_tools.items()
        ],
        # Creation-time tags + this call's tags (this call wins on a same key).
        "tags": merged_tags,
    }

    response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()

    data = response.json()
    result = AgentLoopResult(
        explanation=data["explanation"],
        status=data["status"],
        decision_identifier=data["decision_identifier"],
        should_stop_network=data["should_stop_network"],
        findings=_parse_findings(data.get("findings", [])),
    )
    callback._evaluated = True

    if result.should_stop_network and not _observability_call :
        raise NetworkHaltedError(
            explanation=result.explanation,
            status=result.status,
            decision_identifier=result.decision_identifier,
            findings=result.findings,
        )

    return result
