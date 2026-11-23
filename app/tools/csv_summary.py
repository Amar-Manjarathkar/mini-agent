import csv

from .workspace import relative_name, resolve_workspace_path


def _parse_number(raw: str) -> float | None:
    cleaned = (
        raw.strip()
        .replace(",", "")
        .replace("$", "")
        .replace("€", "")
        .replace("%", "")
    )

    if not cleaned:
        return None

    return float(cleaned)


def csv_summary(path: str, column: str, operation: str = "sum") -> str:
    """Summarise one numeric column of a CSV file in the workspace."""

    if operation not in ("sum", "average", "count", "min", "max"):
        raise ValueError(
            "operation must be one of: sum, average, count, min, max"
        )

    target = resolve_workspace_path(path)

    if target.suffix.lower() != ".csv":
        raise ValueError("csv_summary only accepts .csv files")

    if not target.exists():
        raise ValueError(f"file not found: {path}")

    with target.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")

        if column not in reader.fieldnames:
            available = ", ".join(reader.fieldnames)
            raise ValueError(
                f"column '{column}' not found in {path} "
                f"(available: {available})"
            )

        values = []
        for row in reader:
            try:
                value = _parse_number(row.get(column) or "")
            except ValueError as exc:
                raise ValueError(
                    f"column '{column}' contains a non-numeric value: "
                    f"{row.get(column)!r}"
                ) from exc

            if value is not None:
                values.append(value)

    if not values:
        raise ValueError(f"column '{column}' has no numeric values")

    if operation == "sum":
        result = sum(values)
    elif operation == "average":
        result = sum(values) / len(values)
    elif operation == "count":
        result = len(values)
    elif operation == "min":
        result = min(values)
    else:
        result = max(values)

    return (
        f"{operation} of column '{column}' = {round(result, 2)} "
        f"({len(values)} rows, file: {relative_name(target)})"
    )
