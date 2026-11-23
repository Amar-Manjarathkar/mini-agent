from app.logging_config import setup_logging
from app.tools.registry import execute_tool


setup_logging("WARNING")


# (label, tool_name, raw_arguments, expected result)
CASES = [
    ("valid call", "calculator", '{"expression": "25 * 45"}', "1125"),
    (
        "missing required arg",
        "calculator",
        '{"wrong": "25"}',
        "Error: missing required arguments: ['expression']",
    ),
    ("unknown tool", "unknown_tool", "{}", "Error: unknown tool 'unknown_tool'"),
    ("invalid JSON", "calculator", "invalid json", "Error: tool arguments must be valid JSON."),
    (
        "unexpected extra arg",
        "calculator",
        '{"expression": "1 + 1", "x": 2}',
        "Error: unexpected arguments: ['x']",
    ),
    ("wrong type", "calculator", '{"expression": 25}', "Error: 'expression' must be a string."),
    ("arguments not an object", "calculator", '["25 * 45"]', "Error: tool arguments must be a JSON object."),
    ("no arguments", "current_datetime", "", None),
    ("bad enum value", "csv_summary", '{"path": "sales.csv", "column": "revenue", "operation": "median"}', "Error: 'operation' must be one of ['sum', 'average', 'count', 'min', 'max']."),
    ("tool raises", "calculator", '{"expression": "25 *"}', "Tool execution error: Invalid calculation: 25 *"),
]


def main():
    failures = 0

    for label, tool_name, raw_arguments, expected in CASES:
        result = execute_tool(tool_name, raw_arguments)

        if expected is None:
            ok = not result.startswith(("Error:", "Tool execution error:"))
        else:
            ok = result == expected

        print(f"{'PASS' if ok else 'FAIL'}  [{label}] -> {result}")

        if not ok:
            failures += 1
            print(f"      expected: {expected}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
