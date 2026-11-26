"""Milestone 6: multi-tool registry, individual tools and a combined workflow."""

import json
import re
from pathlib import Path

from app.agent import Agent
from app.logging_config import setup_logging
from app.tools.registry import execute_tool, get_tool, get_tool_schemas
from app.tools.workspace import WORKSPACE_ROOT

from test_helpers import FakeLLM, run_tests, text_response, tool_calls_response


setup_logging("CRITICAL")


# ---------------------------------------------------------------------------
# Registry consistency
# ---------------------------------------------------------------------------

def test_every_schema_has_a_function():
    schemas = get_tool_schemas()
    names = [schema["function"]["name"] for schema in schemas]

    assert len(names) == len(set(names)), f"duplicate tool names: {names}"
    assert set(names) == {
        "calculator",
        "read_file",
        "write_file",
        "csv_summary",
        "current_datetime",
        "date_add",
        "remember",
        "recall",
        "search_docs",
    }, names

    for schema in schemas:
        spec = get_tool(schema["function"]["name"])
        assert spec is not None
        assert callable(spec.function)
        assert spec.parameters.get("type") == "object"


# ---------------------------------------------------------------------------
# File reader
# ---------------------------------------------------------------------------

def test_read_file_returns_csv_text():
    result = execute_tool("read_file", '{"path": "sales.csv"}')

    assert "revenue" in result
    assert "239.88" in result


def test_read_file_truncates():
    result = execute_tool("read_file", '{"path": "sales.csv", "max_chars": 20}')

    assert "truncated" in result


def test_read_file_blocks_path_escape():
    result = execute_tool("read_file", '{"path": "../app/agent.py"}')

    assert result.startswith("Tool execution error:")
    assert "workspace" in result


def test_read_file_rejects_unsupported_type():
    result = execute_tool("read_file", '{"path": "payload.exe"}')

    assert result.startswith("Tool execution error:")
    assert "unsupported file type" in result


def test_read_file_missing_file():
    result = execute_tool("read_file", '{"path": "nope.txt"}')

    assert result == "Tool execution error: file not found: nope.txt"


# ---------------------------------------------------------------------------
# File writer
# ---------------------------------------------------------------------------

def test_write_then_read_roundtrip():
    target = WORKSPACE_ROOT / "reports" / "roundtrip.txt"

    try:
        written = execute_tool(
            "write_file",
            json.dumps({"path": "reports/roundtrip.txt", "content": "hello agent"}),
        )

        assert written.startswith("Wrote 11 characters")
        assert target.read_text(encoding="utf-8") == "hello agent"
        assert execute_tool("read_file", '{"path": "reports/roundtrip.txt"}') == (
            "hello agent"
        )
    finally:
        target.unlink(missing_ok=True)


def test_write_file_append():
    target = WORKSPACE_ROOT / "reports" / "append.txt"

    try:
        execute_tool(
            "write_file",
            json.dumps({"path": "reports/append.txt", "content": "a"}),
        )
        execute_tool(
            "write_file",
            json.dumps(
                {"path": "reports/append.txt", "content": "b", "mode": "append"}
            ),
        )

        assert target.read_text(encoding="utf-8") == "ab"
    finally:
        target.unlink(missing_ok=True)


def test_write_file_blocks_path_escape():
    result = execute_tool(
        "write_file",
        json.dumps({"path": "../hacked.txt", "content": "x"}),
    )

    assert result.startswith("Tool execution error:")
    assert not (Path(WORKSPACE_ROOT).parent / "hacked.txt").exists()


# ---------------------------------------------------------------------------
# CSV summary
# ---------------------------------------------------------------------------

def test_csv_summary_sum():
    result = execute_tool(
        "csv_summary", '{"path": "sales.csv", "column": "revenue"}'
    )

    assert "998.37" in result
    assert "5 rows" in result


def test_csv_summary_average():
    result = execute_tool(
        "csv_summary",
        '{"path": "sales.csv", "column": "units", "operation": "average"}',
    )

    assert "average of column 'units' = 16.2" in result


def test_csv_summary_unknown_column():
    result = execute_tool(
        "csv_summary", '{"path": "sales.csv", "column": "profit"}'
    )

    assert result.startswith("Tool execution error:")
    assert "available" in result


# ---------------------------------------------------------------------------
# Date and time
# ---------------------------------------------------------------------------

def test_current_datetime():
    result = execute_tool("current_datetime", "{}")

    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", result), result


def test_date_add():
    assert execute_tool("date_add", '{"start": "2026-11-23", "days": 10}') == (
        "2026-12-03"
    )
    assert execute_tool("date_add", '{"start": "2026-11-23", "days": -23}') == (
        "2026-10-31"
    )


def test_date_add_rejects_bad_input():
    result = execute_tool("date_add", '{"start": "23.11.2026", "days": 1}')

    assert result.startswith("Tool execution error:")
    assert "ISO date" in result


# ---------------------------------------------------------------------------
# Milestone 6.6 / 6.7: several tools in one task
# ---------------------------------------------------------------------------

def test_multi_tool_agent_workflow():
    report = WORKSPACE_ROOT / "reports" / "test-summary.md"

    try:
        llm = FakeLLM(
            [
                tool_calls_response(
                    ("read_file", '{"path": "sales.csv", "max_chars": 500}'),
                    (
                        "csv_summary",
                        '{"path": "sales.csv", "column": "revenue"}',
                    ),
                ),
                tool_calls_response(
                    (
                        "write_file",
                        json.dumps(
                            {
                                "path": "reports/test-summary.md",
                                "content": (
                                    "# Sales summary\n\n"
                                    "Total revenue: 998.37\n"
                                ),
                            }
                        ),
                    )
                ),
                text_response(
                    "Total revenue is 998.37. I saved the summary to "
                    "reports/test-summary.md."
                ),
            ]
        )

        result = Agent(llm=llm, max_steps=6).run(
            "Read sales.csv, calculate total revenue, and write a summary report."
        )

        assert "998.37" in result
        assert report.exists(), "the report file was not created"
        assert "998.37" in report.read_text(encoding="utf-8")

        tool_contents = [m["content"] for m in llm.tool_messages()]

        assert "revenue" in tool_contents[0]          # read_file
        assert "998.37" in tool_contents[1]           # csv_summary
        assert tool_contents[2].startswith("Wrote")   # write_file
    finally:
        report.unlink(missing_ok=True)


if __name__ == "__main__":
    run_tests(
        [
            test_every_schema_has_a_function,
            test_read_file_returns_csv_text,
            test_read_file_truncates,
            test_read_file_blocks_path_escape,
            test_read_file_rejects_unsupported_type,
            test_read_file_missing_file,
            test_write_then_read_roundtrip,
            test_write_file_append,
            test_write_file_blocks_path_escape,
            test_csv_summary_sum,
            test_csv_summary_average,
            test_csv_summary_unknown_column,
            test_current_datetime,
            test_date_add,
            test_date_add_rejects_bad_input,
            test_multi_tool_agent_workflow,
        ]
    )
