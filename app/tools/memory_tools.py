from app.memory import memory_store


def remember(text: str) -> str:
    """Store one short fact for later sessions."""

    item = memory_store().add(text)
    return f"Remembered: {item.text}"


def recall(query: str) -> str:
    """Search stored facts by keyword."""

    store = memory_store()
    items = store.search(query)

    if items:
        return "\n".join(f"- {item.text}" for item in items)

    # A small model often queries with the wrong word. Showing the newest
    # facts is more useful than an empty answer.
    recent = store.all()[-3:]

    if recent:
        lines = "\n".join(f"- {item.text}" for item in recent)
        return f"No exact match for '{query}'. Recent memories:\n{lines}"

    return f"No memories match '{query}'."
