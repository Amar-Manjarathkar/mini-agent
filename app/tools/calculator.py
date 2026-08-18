import ast
import operator


# Allowed operators
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Only numbers are allowed")

    if isinstance(node, ast.UnaryOp):
        operation = _OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported unary operator")

        return operation(_evaluate(node.operand))

    if isinstance(node, ast.BinOp):
        operation = _OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported operator")

        left = _evaluate(node.left)
        right = _evaluate(node.right)

        return operation(left, right)

    raise ValueError("Invalid mathematical expression")


def calculate(expression: str):
    """
    Safely evaluate a mathematical expression.

    Examples:
        25 * 45
        100 / 4
        (10 + 5) * 2
    """

    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree.body)

        return result

    except Exception as exc:
        raise ValueError(
            f"Invalid calculation: {expression}"
        ) from exc