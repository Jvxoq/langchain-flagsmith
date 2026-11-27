"""Local tools for the example agents. No outside keys."""

from __future__ import annotations

import datetime as dt
import pathlib
import re

from langchain_core.tools import tool

NOTES = pathlib.Path(__file__).with_name("flagsmith_notes.md")


@tool
def search_docs(query: str) -> str:
    """Search the bundled Flagsmith notes. Returns the best matching lines."""
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    lines = [ln.strip() for ln in NOTES.read_text().splitlines() if ln.strip() and ln[0] != "#"]
    scored = sorted(
        ((sum(w in ln.lower() for w in words), ln) for ln in lines), key=lambda t: -t[0]
    )
    hits = [ln for score, ln in scored[:3] if score > 0]
    return "\n".join(hits) or "No match in the notes."


@tool
def get_time() -> str:
    """Return the current UTC time."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


TOOLS = {"tool_search_docs": search_docs, "tool_get_time": get_time}
