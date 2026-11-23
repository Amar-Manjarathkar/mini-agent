"""Tool schemas sent to the LLM.

This file is the single source of truth for the LLM-facing contract of every
tool. The registry pairs each schema with the Python function that implements
it, so adding a tool means: add a schema here, write the function, register it.
"""

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": (
            "Perform a mathematical calculation. "
            "Use this tool when the user asks for arithmetic "
            "or a mathematical expression."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "Mathematical expression such as "
                        "'25 * 45' or '(10 + 5) * 2'."
                    ),
                }
            },
            "required": ["expression"],
        },
    },
}

READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read a text file from the workspace folder. "
            "Supported types: txt, md, csv, json, log. "
            "Use relative paths such as 'sales.csv' or 'reports/summary.md'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the workspace folder.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": (
                        "Maximum number of characters to return. "
                        "Defaults to 4000."
                    ),
                },
            },
            "required": ["path"],
        },
    },
}

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Create or update a text file inside the workspace folder. "
            "Use mode 'append' to add to an existing file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path relative to the workspace folder, "
                        "for example 'report.md'."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "Full text to write to the file.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["write", "append"],
                    "description": "Overwrite the file (write) or add to it (append).",
                },
            },
            "required": ["path", "content"],
        },
    },
}

CSV_SUMMARY_TOOL = {
    "type": "function",
    "function": {
        "name": "csv_summary",
        "description": (
            "Summarise one numeric column of a CSV file in the workspace. "
            "Use this instead of doing arithmetic by hand on file contents."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "CSV path relative to the workspace folder.",
                },
                "column": {
                    "type": "string",
                    "description": "Name of the column to summarise.",
                },
                "operation": {
                    "type": "string",
                    "enum": ["sum", "average", "count", "min", "max"],
                    "description": "Aggregation to apply. Defaults to sum.",
                },
            },
            "required": ["path", "column"],
        },
    },
}

CURRENT_DATETIME_TOOL = {
    "type": "function",
    "function": {
        "name": "current_datetime",
        "description": "Get the current date and time.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": (
                        "IANA timezone such as 'Europe/Berlin' or "
                        "'UTC'. Defaults to the local timezone."
                    ),
                }
            },
            "required": [],
        },
    },
}

DATE_ADD_TOOL = {
    "type": "function",
    "function": {
        "name": "date_add",
        "description": "Add or subtract days from a date.",
        "parameters": {
            "type": "object",
            "properties": {
                "start": {
                    "type": "string",
                    "description": "Start date in ISO format, e.g. 2026-11-23.",
                },
                "days": {
                    "type": "integer",
                    "description": "Days to add; use a negative value to subtract.",
                },
            },
            "required": ["start", "days"],
        },
    },
}


BUILTIN_TOOL_SCHEMAS = [
    CALCULATOR_TOOL,
    READ_FILE_TOOL,
    WRITE_FILE_TOOL,
    CSV_SUMMARY_TOOL,
    CURRENT_DATETIME_TOOL,
    DATE_ADD_TOOL,
]
