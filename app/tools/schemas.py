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


REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember",
        "description": (
            "Store one short fact about the user or the project so it is "
            "available in later sessions. Use it when the user says "
            "'remember that...' or shares a lasting preference."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "One self-contained sentence to remember.",
                }
            },
            "required": ["text"],
        },
    },
}

RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall",
        "description": (
            "Search stored long-term memories by keyword. Facts are also "
            "injected into the system prompt, so use this only when you need "
            "to look something specific up."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords to search for.",
                }
            },
            "required": ["query"],
        },
    },
}


SEARCH_DOCS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": (
            "Search the company documents and return the most relevant "
            "passages with their source file. Use this for any question about "
            "policies (annual leave, expenses, remote work, security), the "
            "incident runbook (error codes such as E-1042 and E-2077, "
            "escalation, postmortems), or this project. Call it before "
            "answering instead of guessing, and mention the source file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural-language search text, for example "
                        "'payments gateway timeout' or 'error E-2077'."
                    ),
                },
                "k": {
                    "type": "integer",
                    "description": (
                        "Number of passages to return. Defaults to 3, "
                        "maximum 10."
                    ),
                },
            },
            "required": ["query"],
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
    REMEMBER_TOOL,
    RECALL_TOOL,
    SEARCH_DOCS_TOOL,
]
