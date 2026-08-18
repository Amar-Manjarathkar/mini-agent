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