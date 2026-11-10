"""Query construction strategies for Track 2 conversational retrieval.

The retrieval and scoring code should remain independent of how conversation
context is added to a turn.  Rewriting is intentionally left as an extension
point for a teammate's model-based implementation.
"""
import re


NO_HISTORY = "no previous conversation"
_EXCHANGE_START = re.compile(
    r"(?im)^\s*(?:q|user|question|turn\s*\d+)\s*:\s*"
)


def current_query(turn):
    """Return only the current turn query."""
    return turn["query"].strip()


def full_history_query(turn):
    """Return the full stored history followed by the current query."""
    history = _clean_history(turn.get("conversation_history", ""))
    return _join_parts(history, turn["query"])


def short_history_query(turn, num_previous_turns=2):
    """Return the last one or two stored turns followed by the current query.

    The dataset stores history as text.  When speaker/turn labels are present,
    they are used as boundaries; otherwise the history is treated as one
    indivisible block rather than being truncated by characters.
    """
    if num_previous_turns < 1:
        raise ValueError("num_previous_turns must be at least 1")

    history = _clean_history(turn.get("conversation_history", ""))
    if not history:
        return current_query(turn)

    turns = _split_history(history)
    if len(turns) > num_previous_turns:
        turns = turns[-num_previous_turns:]
    return _join_parts("\n".join(turns), turn["query"])


def rewrite_query(turn):
    """Extension point for the model-based rewrite strategy."""
    raise NotImplementedError(
        "rewrite_query is not implemented; provide the team's rewrite model"
    )


def build_query(turn, strategy, num_previous_turns=2):
    """Build a retrieval query for a named strategy."""
    if strategy == "current":
        return current_query(turn)
    if strategy in {"history", "full_history"}:
        return full_history_query(turn)
    if strategy == "short_history":
        return short_history_query(turn, num_previous_turns)
    if strategy == "rewrite":
        return rewrite_query(turn)
    raise ValueError(f"unknown query strategy: {strategy}")


def _clean_history(history):
    history = (history or "").strip()
    if history.lower().startswith(NO_HISTORY):
        return ""
    return history


def _join_parts(history, query):
    parts = [part.strip() for part in (history, query) if part and part.strip()]
    return "\n\n".join(parts)


def _split_history(history):
    matches = list(_EXCHANGE_START.finditer(history))
    if not matches:
        return [history]
    return [
        history[start:end].strip()
        for start, end in zip(
            (match.start() for match in matches),
            [match.start() for match in matches[1:]] + [len(history)],
        )
        if history[start:end].strip()
    ]
