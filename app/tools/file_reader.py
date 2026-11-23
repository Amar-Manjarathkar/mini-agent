from .workspace import ALLOWED_READ_SUFFIXES, relative_name, resolve_workspace_path


def read_file(path: str, max_chars: int = 4000) -> str:
    """Read a text file from the workspace sandbox."""

    target = resolve_workspace_path(path)

    if target.suffix.lower() not in ALLOWED_READ_SUFFIXES:
        allowed = ", ".join(sorted(ALLOWED_READ_SUFFIXES))
        raise ValueError(
            f"unsupported file type '{target.suffix}' (allowed: {allowed})"
        )

    if not target.exists():
        raise ValueError(f"file not found: {path}")

    if not target.is_file():
        raise ValueError(f"not a file: {path}")

    text = target.read_text(encoding="utf-8", errors="replace")

    if not text:
        return f"{relative_name(target)} is empty."

    if len(text) > max_chars:
        text = (
            text[:max_chars]
            + f"\n... [truncated, {len(text)} characters in total]"
        )

    return text
