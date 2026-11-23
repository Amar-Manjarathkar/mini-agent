"""Workspace sandbox shared by the file tools.

Every file tool resolves its path through this module, so a tool can never
read or write outside one folder no matter what the LLM asks for.
"""

import os
from pathlib import Path


WORKSPACE_ROOT = Path(
    os.getenv(
        "MINI_AGENT_WORKSPACE",
        Path(__file__).resolve().parents[2] / "workspace",
    )
)

ALLOWED_READ_SUFFIXES = {".txt", ".md", ".csv", ".json", ".log"}


def _is_inside(child: Path, root: Path) -> bool:
    child_text = os.path.normcase(str(child))
    root_text = os.path.normcase(str(root))
    return child_text == root_text or child_text.startswith(root_text + os.sep)


def resolve_workspace_path(raw_path: str) -> Path:
    """Turn a relative path from the LLM into an absolute path inside the workspace."""

    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path must be a non-empty string")

    root = WORKSPACE_ROOT.resolve()
    candidate = (root / raw_path.strip()).resolve()

    if not _is_inside(candidate, root):
        raise ValueError(
            f"path must stay inside the workspace folder ({root})"
        )

    return candidate


def relative_name(path: Path) -> str:
    """Return the workspace-relative form of a path, for tool messages."""

    try:
        return path.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name
