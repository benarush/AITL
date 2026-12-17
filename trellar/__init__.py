from ._sub_agent import sub_agent
from .agent_loop import (
    AgentLoopResult,
    Finding,
    NetworkHaltedError,
    ObservabilityMode,
    evaluate_confidence,
    trellar_langchain_agent,
    trellar_langchain_single_call,
    trellar_strands_agent,
    trellar_strands_single_call,
    # Deprecated aliases of the trellar_* functions above (emit DeprecationWarning).
    get_agent_guard,
    get_single_call_guard,
    get_strands_guard,
    get_strands_single_call_guard,
)

__all__ = [
    "trellar_langchain_agent",
    "trellar_langchain_single_call",
    "trellar_strands_agent",
    "trellar_strands_single_call",
    "evaluate_confidence",
    "sub_agent",
    "AgentLoopResult",
    "Finding",
    "NetworkHaltedError",
    "ObservabilityMode",
    # Deprecated
    "get_agent_guard",
    "get_single_call_guard",
    "get_strands_guard",
    "get_strands_single_call_guard",
]
