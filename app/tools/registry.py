"""The tool execution boundary.

The LLM proposes a tool call as text. This module is the only place where that
text becomes a Python call, so every safeguard lives here:

  1. unknown tool name            -> rejected
  2. invalid JSON                 -> rejected
  3. arguments must be an object  -> rejected
  4. missing required arguments   -> rejected
  5. unexpected arguments         -> rejected
  6. wrong argument types/enums   -> rejected
  7. the function raises          -> caught, returned as text
  8. the function hangs           -> timeout, returned as text
  9. the result is huge           -> truncated

Every failure is returned as a string, never raised, so the agent loop can
hand it back to the LLM and keep going.
"""

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .calculator import calculate
from .csv_summary import csv_summary
from .datetime_tool import current_datetime, date_add
from .doc_search import search_docs
from .file_reader import read_file
from .file_writer import write_file
from .memory_tools import recall, remember
from .schemas import (
    CALCULATOR_TOOL,
    CSV_SUMMARY_TOOL,
    CURRENT_DATETIME_TOOL,
    DATE_ADD_TOOL,
    READ_FILE_TOOL,
    RECALL_TOOL,
    REMEMBER_TOOL,
    SEARCH_DOCS_TOOL,
    WRITE_FILE_TOOL,
)


logger = logging.getLogger("mini_agent.tools")

DEFAULT_TOOL_TIMEOUT = 10.0
MAX_RESULT_CHARS = 4000


@dataclass(frozen=True)
class ToolSpec:
    """A tool is a schema plus the function that implements it."""

    schema: dict
    function: Callable[..., Any]
    timeout: float = DEFAULT_TOOL_TIMEOUT

    @property
    def name(self) -> str:
        return self.schema["function"]["name"]

    @property
    def parameters(self) -> dict:
        return self.schema["function"]["parameters"]


# Tool name -> ToolSpec. This is the registry the agent executes against.
TOOLS: dict[str, ToolSpec] = {}


def register_tool(
    schema: dict,
    function: Callable[..., Any],
    timeout: float = DEFAULT_TOOL_TIMEOUT,
) -> ToolSpec:
    """Add a tool to the registry. Raises on duplicate names."""

    spec = ToolSpec(schema=schema, function=function, timeout=timeout)

    if spec.name in TOOLS:
        raise ValueError(f"tool '{spec.name}' is already registered")

    TOOLS[spec.name] = spec
    logger.debug("registered tool %s (timeout=%ss)", spec.name, timeout)

    return spec


def unregister_tool(name: str) -> None:
    """Remove a tool. Mainly used by tests."""

    TOOLS.pop(name, None)


def get_tool(name: str) -> ToolSpec | None:
    return TOOLS.get(name)


def get_tool_schemas() -> list[dict]:
    """The schemas to send to the LLM."""

    return [spec.schema for spec in TOOLS.values()]


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------

register_tool(CALCULATOR_TOOL, calculate)
register_tool(READ_FILE_TOOL, read_file)
register_tool(WRITE_FILE_TOOL, write_file)
register_tool(CSV_SUMMARY_TOOL, csv_summary)
register_tool(CURRENT_DATETIME_TOOL, current_datetime)
register_tool(DATE_ADD_TOOL, date_add)
register_tool(REMEMBER_TOOL, remember)
register_tool(RECALL_TOOL, recall)
register_tool(SEARCH_DOCS_TOOL, search_docs)


# Kept for backwards compatibility with earlier steps.
TOOL_SCHEMAS = get_tool_schemas()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _matches_type(value: Any, expected: str | None) -> bool:
    if expected is None:
        return True

    if expected == "string":
        return isinstance(value, str)

    if expected == "number":
        return not isinstance(value, bool) and isinstance(value, (int, float))

    if expected == "integer":
        return not isinstance(value, bool) and isinstance(value, int)

    if expected == "boolean":
        return isinstance(value, bool)

    if expected == "object":
        return isinstance(value, dict)

    if expected == "array":
        return isinstance(value, list)

    # Unknown JSON Schema type: don't block the call on it.
    return True


def _validate_arguments(spec: ToolSpec, arguments: dict) -> str | None:
    """Return an error message, or None when the arguments are acceptable."""

    properties = spec.parameters.get("properties", {})
    required = spec.parameters.get("required", [])

    missing = [name for name in required if name not in arguments]

    if missing:
        return f"Error: missing required arguments: {missing}"

    unexpected = [name for name in arguments if name not in properties]

    if unexpected:
        return f"Error: unexpected arguments: {unexpected}"

    for name, value in arguments.items():
        rule = properties[name]
        expected = rule.get("type")

        if not _matches_type(value, expected):
            return f"Error: '{name}' must be a {expected}."

        allowed = rule.get("enum")

        if allowed is not None and value not in allowed:
            return f"Error: '{name}' must be one of {allowed}."

    return None


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _call_with_timeout(
    function: Callable[..., Any],
    arguments: dict,
    timeout: float,
) -> Any:
    """Run a tool in a daemon thread so a hang cannot block the agent."""

    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = function(**arguments)
        except BaseException as exc:  # noqa: BLE001 - reported to the LLM
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)

    if worker.is_alive():
        raise TimeoutError(f"tool timed out after {timeout:g}s")

    if "error" in outcome:
        raise outcome["error"]

    return outcome.get("value")


def _truncate(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text

    return (
        text[:MAX_RESULT_CHARS]
        + f"\n... [truncated, {len(text)} characters in total]"
    )


def execute_tool(tool_name: str, raw_arguments: str | None) -> str:
    """Validate and safely execute an LLM-requested tool call."""

    started = time.perf_counter()

    # 1. The tool must exist.
    spec = get_tool(tool_name)

    if spec is None:
        logger.warning("rejected unknown tool %r", tool_name)
        return f"Error: unknown tool '{tool_name}'"

    # 2. Arguments must be JSON (an empty string means "no arguments").
    if raw_arguments is None or (
        isinstance(raw_arguments, str) and not raw_arguments.strip()
    ):
        arguments: Any = {}
    else:
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            logger.warning("rejected invalid JSON for %s: %r", tool_name, raw_arguments)
            return "Error: tool arguments must be valid JSON."

    # 3. Arguments must be a JSON object.
    if not isinstance(arguments, dict):
        logger.warning("rejected non-object arguments for %s", tool_name)
        return "Error: tool arguments must be a JSON object."

    # 4-6. Required, unexpected, types, enums.
    error = _validate_arguments(spec, arguments)

    if error:
        logger.warning("%s rejected: %s", tool_name, error)
        return error

    # 7-9. Execute safely, catch failures, limit output size.
    try:
        result = _call_with_timeout(spec.function, arguments, spec.timeout)
        text = _truncate(str(result))
        logger.info(
            "tool %s ok in %.0f ms (args=%s)",
            tool_name,
            (time.perf_counter() - started) * 1000,
            _short(arguments),
        )
        return text

    except TimeoutError as exc:
        logger.error("tool %s timed out: %s", tool_name, exc)
        return f"Tool execution error: {exc}"

    except Exception as exc:  # noqa: BLE001 - reported to the LLM
        logger.error("tool %s failed: %s", tool_name, exc)
        return f"Tool execution error: {exc}"


def _short(value: Any, limit: int = 200) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."
