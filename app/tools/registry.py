from .calculator import calculate
from .schemas import CALCULATOR_TOOL

TOOLS = {
    "calculator": calculate,
}

TOOL_SCHEMAS = [
    CALCULATOR_TOOL,
]