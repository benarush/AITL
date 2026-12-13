from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

# Key under which the sub-agent label travels in a LangChain ``RunnableConfig["metadata"]``.
# LangChain forwards it to callbacks (``kwargs["metadata"]``) and never to the model provider.
SUB_AGENT_METADATA_KEY = "trellar_sub_agent"

_MAX_NAME_LENGTH = 64
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def sub_agent(name: str) -> Dict[str, Dict[str, str]]:
    """Return a LangChain config that labels an LLM call with a stable sub-agent name.

    The name identifies *which* sub-agent makes the call, independently of its system
    prompt (which may be dynamic). Pass it as the call's ``config``::

        llm.invoke(messages, config=trellar.sub_agent("planner"))

    or bind it once::

        planner_llm = llm.with_config(trellar.sub_agent("planner"))

    Names must be static and descriptive (1-64 chars of ``A-Za-z0-9_.-``); do not build
    them from per-request data such as user ids.

    Raises:
        TypeError: ``name`` is not a string.
        ValueError: ``name`` is empty, too long, or has characters outside ``A-Za-z0-9_.-``.
    """
    if not isinstance(name, str):
        raise TypeError(f"sub_agent name must be a string, got {type(name).__name__}")
    if not name or len(name) > _MAX_NAME_LENGTH or not _NAME_PATTERN.match(name):
        raise ValueError(
            f"Invalid sub_agent name {name!r}: use 1-{_MAX_NAME_LENGTH} characters from "
            "A-Z, a-z, 0-9, '_', '.' or '-' (a stable name such as 'planner')."
        )
    return {"metadata": {SUB_AGENT_METADATA_KEY: name}}


def read_sub_agent(metadata: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return the sub-agent label from callback ``metadata``, or ``None`` if absent/invalid."""
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get(SUB_AGENT_METADATA_KEY)
    return value if isinstance(value, str) and value else None
