# trellar

[![PyPI version](https://img.shields.io/pypi/v/trellar.svg)](https://pypi.org/project/trellar/)
[![Python](https://img.shields.io/pypi/pyversions/trellar.svg)](https://pypi.org/project/trellar/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/benarush/AITL/actions/workflows/ci.yml/badge.svg)](https://github.com/benarush/AITL/actions/workflows/ci.yml)

The Python SDK for **Trellar**, the trust layer for autonomous multi-agent systems. Trellar is an AI governance platform that sits above your existing agent frameworks (LangChain, LangGraph, Strands Agents and more) and gives your team visibility and control over what your agents do in production, so you can extend their autonomy with confidence.

Connecting takes one callback on your agent run. Trellar monitors the run outside the execution path, so it adds no latency to your agents, and it evaluates the run against what each agent is meant to do. Trellar can evaluate each run automatically when it finishes. For finer control, call `evaluate_confidence()` wherever you want a verdict, either to gate the next step or just to record it. Context, trace ID, and agent name are picked up automatically — no manual wiring.

This library cannot be used without an API key from [trellar.io](https://trellar.io).

---

## Create an account and API key

[trellar.io](https://trellar.io) is the only place that issues API keys for this library. Create an account there, then generate an API key from the dashboard. Without that key, `evaluate_confidence()` cannot authenticate and the client will not work.

Then pass the key into the SDK (see [Environment Variables](#environment-variables)):

- `evaluate_confidence(api_key="...")`, or
- `TRELLAR_API_KEY` in the environment

---

## Installation

Install `trellar` with the extra for the framework you use:

```bash
pip install "trellar[langchain]"   # LangChain / LangGraph (Python 3.9+)
pip install "trellar[strands]"     # Strands Agents (Python 3.10+)
pip install "trellar[langchain,strands]"   # both (Python 3.10+)
```

An extra is required because agent runs are captured through the framework's own hooks: a LangChain callback handler (`trellar_langchain_agent`) or a Strands hook provider (`trellar_strands_agent`). The base package requires Python 3.9+; the `strands` extra requires Python 3.10+.

---

## Quick Start

Start by observing your agent. Set your API key, add the Trellar callback to your run, and Trellar evaluates the run automatically when it finishes. You don't need to call `evaluate_confidence()` yourself.

```bash
export TRELLAR_API_KEY=your-api-key
```

```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from trellar import trellar_langchain_agent, ObservabilityMode

@tool
def search_docs(query: str) -> str:
    """Search the internal docs."""
    return "The office opens at 9am."

graph = create_react_agent(model, tools=[search_docs])

# agent_name must be a stable, unique name for this agent graph — the
# backend uses it to track the graph's network profile across runs.
trellar_agent = trellar_langchain_agent("research-agent", ObservabilityMode.ALWAYS)

# The run is captured and evaluated when invoke() finishes.
# Context, trace_id, and agent_name are picked up automatically.
graph.invoke(
    {"messages": [("user", "What time does the office open?")]},
    config={"callbacks": [trellar_agent]},
)
```

The run is sent to Trellar when `invoke()` returns, and the result appears in your dashboard at [trellar.io](https://trellar.io).

> **Evaluation needs some context.** Trellar evaluates the run from the events it captured, so the run should include at least one agent call or tool call. A run with nothing in it gives the evaluation too little to work with.

Want to read the result in your code, or stop the graph when a run is critical? See [Where to call `evaluate_confidence`](#where-to-call-evaluate_confidence).

---

## Strands Agents

```bash
pip install "trellar[strands]"   # requires Python 3.10+
```

```python
from strands import Agent
from strands.multiagent import GraphBuilder
from trellar import trellar_strands_agent, ObservabilityMode

# ALWAYS: the run is evaluated automatically when it finishes (no manual call needed).
trellar_agent = trellar_strands_agent("research-agent", ObservabilityMode.ALWAYS)

# Give every agent a stable name.
searcher = Agent(name="searcher")
reporter = Agent(name="reporter")

# Register the Trellar agent on the Graph/Swarm: the whole run is one trace, and every
# node's Agent is bound automatically (no need for `hooks=[trellar_agent]` on each one).
builder = GraphBuilder()
builder.add_node(searcher, "searcher")
builder.add_node(reporter, "reporter")
builder.add_edge("searcher", "reporter")
builder.set_entry_point("searcher")
builder.set_hook_providers([trellar_agent])
graph = builder.build()

graph("Find me something to report on")
```

A standalone Agent (no Graph/Swarm) still needs `Agent(hooks=[trellar_agent])`. Passing it to a graph's Agents as well is harmless.

With `ObservabilityMode.ALWAYS` (as above) nothing else is needed. Without an `ObservabilityMode`, nothing is evaluated unless you call `evaluate_confidence()` from inside the run (a graph node or a tool), exactly as with LangChain. See `orchestrations_examples/our_lab_with_aviran/car_stocks_buy_mcp_celery.py/car_stocks_buy_from_remote_provider_orchestration_strands.py` for a full example.

### `trellar_strands_single_call`

For one Agent called once (no Graph/Swarm). The run is over when the call returns, so a manual `evaluate_confidence()` isn't possible: the run is evaluated automatically (`ObservabilityMode.ALWAYS` is the default here; pass `ObservabilityMode.NONE` to only record). Read the result off the Trellar agent:

```python
from strands import Agent
from trellar import trellar_strands_single_call

trellar_agent = trellar_strands_single_call("faq-agent")
agent = Agent(name="faq_agent", hooks=[trellar_agent])
agent("What time does the office open?")

result = trellar_agent.trellar_evaluate_result   # AgentLoopResult, or None
error = trellar_agent.trellar_evaluate_error     # the exception, if the auto-triggered call failed
```

Requests are marked `single_call: true` in the payload. Not covered: `agent.structured_output()` and calling a Strands `Model` directly. See `orchestrations_examples/our_lab_with_aviran/single_llm_agent/simple_llm_call_strands.py`.

---

## Where to call `evaluate_confidence`

Call it from a graph node, at the point in the run you want evaluated, while the run is still in progress — the callback handler is released as soon as the root run ends, so calling it after `invoke()` returns raises `ValueError`. The payload is the events captured **so far** — later nodes are not included.

There are two ways to get the evaluation:

### 1. Gate — validate before the graph continues

Put the call on an edge you do not want the graph to cross until Trellar has evaluated the run. Use `result.is_critical` / `result.findings` to decide whether to proceed or stop.

```python
def confidence_gate(state):
    result = evaluate_confidence()
    if result.is_critical:
        return {**state, "halt": True, "reason": result.explanation, "findings": result.findings}
    return {**state, "halt": False}
```

Wire that node in front of the next step, and only continue when the run is not critical.

### 2. Observe — record the evaluation, do not restrict the graph

If you only want the run evaluated and recorded, you don't need a node or a manual call. Set an `ObservabilityMode` when you create the Trellar agent, and Trellar evaluates the run when it finishes. The graph is never affected.

```python
from trellar import trellar_langchain_agent, ObservabilityMode

trellar_agent = trellar_langchain_agent("research-agent", ObservabilityMode.ALWAYS)
graph.invoke(inputs, config={"callbacks": [trellar_agent]})
```

Use `ObservabilityMode.IF_NOT_EVALUATED` to combine both ways: gate nodes evaluate the run where you need them, and any run that no node evaluated is still evaluated when it finishes. See [`ObservabilityMode`](#observabilitymode) for the full list of values.

---

## Environment Variables

The SDK always talks to the managed Trellar backend at `https://api.trellar.io` — this is fixed and cannot be overridden via an environment variable or function argument.

The API key itself is created only at [trellar.io](https://trellar.io). Once you have it, you can pass it to `evaluate_confidence(api_key=...)` or set it as an environment variable so you do not pass it on every call:

| Variable | Description | Default |
|---|---|---|
| `TRELLAR_API_KEY` | Bearer token for authentication | *(required)* |

```bash
export TRELLAR_API_KEY=your-api-key
```

```python
result = evaluate_confidence()  # api_key read from the env var
```

---

## API Reference

> **Renamed in this release.** The `get_*_guard` functions are now `trellar_<framework>_agent` / `trellar_<framework>_single_call`. The old names still work but emit a `DeprecationWarning` and will be removed in a future release.
>
> | Deprecated | Use instead |
> |---|---|
> | `get_agent_guard` | `trellar_langchain_agent` |
> | `get_single_call_guard` | `trellar_langchain_single_call` |
> | `get_strands_guard` | `trellar_strands_agent` |
> | `get_strands_single_call_guard` | `trellar_strands_single_call` |

### `trellar_langchain_agent`

```python
trellar_langchain_agent(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.NONE,
    tags: Tags | None = None,
) -> BaseCallbackHandler
```

| Parameter | Type | Description |
|---|---|---|
| `agent_name` | `str` | Stable, unique name identifying this agent graph (e.g. `"research-agent"`) |
| `observability_mode` | `ObservabilityMode` | Controls whether `evaluate_confidence()` is auto-triggered when the graph run finishes. Default `ObservabilityMode.NONE` (no auto-trigger). |
| `tags` | `Tags \| None` | Flat labels attached to every decision record, e.g. `{"customer_id": 5, "topic": "billing"}`. See [Tags](#tags). |

Returns a LangChain callback handler bound to `agent_name`. Pass it to `graph.invoke(..., config={"callbacks": [trellar_agent]})`.

**Raises:**
- `ValueError` — if `agent_name` is empty or blank

#### `ObservabilityMode`

Controls whether the Trellar agent automatically calls `evaluate_confidence()` for you when the graph run finishes (the root `graph.invoke()` call completes), so you don't have to add a manual call yourself.

| Value | Behavior |
|---|---|
| `ObservabilityMode.NONE` | Never auto-call. Default; identical to not passing `observability_mode` at all. |
| `ObservabilityMode.ALWAYS` | Always call `evaluate_confidence()` when the run finishes. |
| `ObservabilityMode.IF_NOT_EVALUATED` | Call `evaluate_confidence()` when the run finishes only if it was not already successfully called earlier in the run (e.g. from a gate node). |

```python
from trellar import trellar_langchain_agent, ObservabilityMode

trellar_agent = trellar_langchain_agent("research-agent", ObservabilityMode.IF_NOT_EVALUATED)
graph.invoke(inputs, config={"callbacks": [trellar_agent]})
# evaluate_confidence() has already run automatically if no node called it.
```

Auto-triggered calls never raise: any error (missing API key, HTTP error, `NetworkHaltedError`, etc.) is caught and logged instead of propagating out of `graph.invoke()`. A manual call to `evaluate_confidence()` still raises normally.

Requests triggered this way are marked in the payload sent to the backend with `observability_call: true` (`false` for a normal, manually-invoked call), so the backend can distinguish automatic observability calls from explicit ones.

### `trellar_langchain_single_call`

```python
trellar_langchain_single_call(
    agent_name: str,
    observability_mode: ObservabilityMode = ObservabilityMode.ALWAYS,
    tags: Tags | None = None,
) -> BaseCallbackHandler
```

Use this instead of `trellar_langchain_agent` when you are calling a chat model directly (`llm.invoke(...)`) with no wrapping LangGraph/chain. Agents built with `create_react_agent` are already compiled graphs under the hood, so they work with `trellar_langchain_agent` as usual — `trellar_langchain_single_call` is only for a genuinely bare model call.

A bare `llm.invoke()` call has no node to call `evaluate_confidence()` from mid-run, and the callback handler is released as soon as the call finishes — so a manual call is never supported here. The run is evaluated automatically (`ObservabilityMode.ALWAYS` is the default here; pass `ObservabilityMode.NONE` to only record). Read the result back from the Trellar agent:

```python
from trellar import trellar_langchain_single_call

trellar_agent = trellar_langchain_single_call("single-llm-call")
llm.invoke(messages, config={"callbacks": [trellar_agent]})

result = trellar_agent.trellar_evaluate_result   # AgentLoopResult, or None if not yet evaluated
error = trellar_agent.trellar_evaluate_error     # the exception, if the auto-triggered call failed
```

Requests made through this Trellar agent are marked in the payload with `single_call: true` (`false` for `trellar_langchain_agent`), so the backend can tell the two apart.

### `evaluate_confidence`

```python
evaluate_confidence(
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
    tags: Tags | None = None,
) -> AgentLoopResult
```

| Parameter | Type | Description |
|---|---|---|
| `api_key` | `str \| None` | Bearer token. Falls back to `TRELLAR_API_KEY` |
| `timeout` | `float` | HTTP request timeout in seconds (default `30.0`) |
| `tags` | `Tags \| None` | Flat labels for this call, merged on top of the tags given at creation (same key: this call wins). See [Tags](#tags). |

`context`, `trace_id`, and `agent_name` are resolved automatically from the active Trellar agent created by `trellar_langchain_agent` — there is no way to pass them manually. Requests always go to `https://api.trellar.io`; callers cannot redirect them.

**Raises:**
- `ValueError` — if no active Trellar agent is found, its `trace_id` cannot be resolved, or `api_key` is missing
- `requests.HTTPError` — on non-2xx HTTP responses
- `NetworkHaltedError` — when `should_stop_network` is true (a rule you configured says the run must halt); it carries `status` and `findings`

### Tags

Tags are flat key/value labels stored on each decision record, so you can later filter and group decisions (by customer, topic, environment, ...).

```python
trellar_agent = trellar_langchain_agent("support-bot", tags={"env": "prod", "topic": "billing"})

def confidence_gate(state):
    return evaluate_confidence(tags={"customer_id": state["customer_id"]})
```

- `Tags` is `Mapping[str, str | int | float | bool]` (a `dict[str, str]` is fine too).
- Pass static tags when creating the Trellar agent (any of the four `trellar_*` functions) and per-run values to `evaluate_confidence(tags=...)`. Since per-run values such as a customer id change on every run, create the Trellar agent per `graph.invoke()` or pass them to `evaluate_confidence`.
- Every value is converted with `str()` before it is sent, so pass values whose `str()` is the form you want stored (for a `UUID`, `str(uuid)` is the usual canonical form). The only special case is `bool`, which becomes `"true"` / `"false"`. `5` and `"5"` are the same tag. Keep values flat and meaningful: a list or dict would be stored as its `str()`, which is rarely what you want.
- At most 20 tags per call; keys are 1-64 characters from `A-Z a-z 0-9 _ . -`; values are 1-200 characters. A request that breaks these limits is rejected by the backend.

### `sub_agent`

Give an LLM call a stable sub-agent name, so Trellar identifies the sub-agent by name instead of inferring it from its system prompt (useful when system prompts are built dynamically). LangChain / LangGraph only; Strands already uses `Agent(name=...)`.

```python
import trellar

graph.invoke(state, config={"callbacks": [trellar_agent]})   # unchanged

def plan(state):
    llm.invoke(messages, config=trellar.sub_agent("planner"))

# or bind the name once
planner_llm = llm.with_config(trellar.sub_agent("planner"))
```

- `trellar.sub_agent(name)` returns `{"metadata": {"trellar_sub_agent": name}}`. LangChain passes it to the callback only; it is never sent to the model provider.
- Use a static name: 1-64 characters from `A-Z a-z 0-9 _ . -`. Anything else raises `ValueError`, so do not build names from per-request data (use `tags` for that).
- The name is sent as `sub_agent_name` on the LLM start events; calls without a name send `None`.
- On Python older than 3.11, async code must pass `config` through the node explicitly so the callbacks propagate (same as for any LangChain callback).

### `AgentLoopResult`

A frozen dataclass with:

| Field | Type | Description |
|---|---|---|
| `status` | `str` | `"clear"`: nothing found. `"critical"`: Trellar found a security event or a critical planning-against-execution problem. `"pending"`: an observability call, so the evaluation is queued and not ready yet. |
| `explanation` | `str` | Short, human-readable summary of the run |
| `findings` | `tuple[Finding, ...]` | The evidence behind a `"critical"` status. Empty when `"clear"` or `"pending"`. |
| `decision_identifier` | `str` | Unique ID for this evaluation, for cross-referencing with the backend |
| `should_stop_network` | `bool` | A rule you configured says the run must halt (see `NetworkHaltedError`) |

Properties: `is_critical`, `is_pending`, `found_security_issue`, `found_planning_issue`, and `has_finding(domain)`.

**Critical does not mean stop.** `status` says what Trellar found; `should_stop_network` says whether one of your rules requires the run to halt. A run can be `"critical"` with `should_stop_network` false when no rule matched, and then `evaluate_confidence()` returns normally.

### `Finding`

A frozen dataclass, one per problem found by one evaluator:

| Field | Type | Description |
|---|---|---|
| `domain` | `str` | Which evaluator found it, e.g. `"security"` or `"planning"`. More domains can be added over time, so treat it as an open string. |
| `node_name` | `str \| None` | The agent or tool it is about. `None` when it concerns the run as a whole. |
| `vectors` | `tuple[str, ...]` | What was found, e.g. `("DATA_LEAK",)` or `("PLAN_DEVIATION",)` |
| `explanation` | `str` | Why, in the evaluator's words |

`NetworkHaltedError` carries `explanation`, `status`, `decision_identifier` and `findings`.


---
## License

MIT — see [LICENSE](LICENSE) for details.
