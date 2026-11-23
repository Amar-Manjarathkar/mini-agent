from .workspace import relative_name, resolve_workspace_path


def write_file(path: str, content: str, mode: str = "write") -> str:
    """Create or update a text file inside the workspace sandbox."""

    if not isinstance(content, str):
        raise ValueError("content must be a string")

    if mode not in ("write", "append"):
        raise ValueError("mode must be 'write' or 'append'")

    target = resolve_workspace_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if mode == "append" and target.exists():
        with target.open("a", encoding="utf-8") as handle:
            handle.write(content)
    else:
        target.write_text(content, encoding="utf-8")

    return (
        f"Wrote {len(content)} characters to {relative_name(target)} "
        f"(mode={mode})."
    )
