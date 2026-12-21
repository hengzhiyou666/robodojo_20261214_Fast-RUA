"""Build a disposable model view from the append-only Conversation transcript."""
from __future__ import annotations

from dataclasses import dataclass

from ..conversation import Conversation


def turn_starts(messages: list[dict]) -> list[int]:
    """Index complete turns. Never separate a multi-call response from its results or photos."""
    starts, pending = [], set()
    for i, message in enumerate(messages):
        role = message["role"]
        if role == "tool":
            key = message.get("tool_call_id")
            if key not in pending:
                raise ValueError(f"Unpaired tool result at message {i}")
            pending.remove(key)
            continue
        if pending:
            raise ValueError(f"Missing tool result before message {i}")
        if role == "assistant":
            starts.append(i)
            for call in message.get("tool_calls", ()):
                key = call.get("id")
                if not key or key in pending:
                    raise ValueError(f"Missing or duplicate tool id at message {i}")
                pending.add(key)
    if pending:
        raise ValueError("Incomplete tool turn at end of history")
    return starts


@dataclass
class View:
    messages: list[dict]
    turns: list[int]
    images: list[int]
    removed: list[int]


_NOTICES = {
    "unknown": "Unrecognized tool. Choose a listed tool by its exact name.",
    "arguments": "Invalid arguments. Check the required fields of the selected tool.",
    "call": "Use one listed tool per decision.",
    "paused": "Repeated decision paused. Choose an available tool.",
}


def omit_rejected_calls(messages, paused, registered=None):
    """Remove rejected examples from paired history, preserving observations and real actions."""
    if registered is None and not paused:
        return messages
    kept = []
    notified = set()
    i = 0
    while i < len(messages):
        m = messages[i]
        i += 1
        calls = m.get("tool_calls", ())
        if m["role"] != "assistant" or not calls:
            if (registered is not None and m["role"] == "assistant" and isinstance(m["content"], str)
                    and ("<tool_call>" in m["content"] or "<function=" in m["content"])):
                m = {"role": "assistant", "content": "[Malformed tool call omitted]"}
            kept.append(m)
            continue

        # turn_starts has checked pairing. Results need not be in call order.
        results = messages[i:i + len(calls)]
        i += len(calls)
        names = {c["id"]: c["function"]["name"] for c in calls}
        rejected = {}
        for r in results:
            key, text = r["tool_call_id"], r["content"]
            name = names[key]
            if registered is not None and name not in registered:
                rejected[key] = "unknown"
            elif registered is not None and text.startswith("Invalid call: "):
                rejected[key] = "call"
            elif registered is not None and text.startswith("Invalid arguments: "):
                rejected[key] = "arguments"
            elif name in paused and text.startswith(("NotExecuted: Repeated decision paused",
                                                      "NotExecuted: Measurement paused",
                                                      "NotExecuted: paused")):
                rejected[key] = "paused"

        # Without a registry retain the previous all-or-nothing pause policy.
        if not rejected or (registered is None and (len(rejected) != len(calls)
                            or any("\nFresh scene:" in r["content"] for r in results))):
            # Some non-streaming gateways return both the raw XML and the
            # parsed calls. The chat template renders the latter on its own.
            if registered is not None and isinstance(m["content"], str) and "<tool_call>" in m["content"]:
                m = dict(m, content=m["content"].partition("<tool_call>")[0].rstrip())
            kept.extend([m, *results])
            continue
        valid = [c for c in calls if c["id"] not in rejected]
        if valid:
            # The raw assistant text may also contain the rejected XML.
            kept.append({"role": "assistant", "content": "", "tool_calls": valid})
            kept.extend(r for r in results if r["tool_call_id"] not in rejected)
        for r in results:
            reason = rejected.get(r["tool_call_id"])
            if not reason:
                continue
            if reason not in notified:
                kept.append({"role": "user", "content": _NOTICES[reason] + " The request was not executed."})
                notified.add(reason)
            # A recovery scan may have followed a rejected call. Its numbered
            # inventory and the next user message's pictures still matter.
            _, marker, fresh = r["content"].partition("\nFresh scene:")
            if marker:
                kept.append({"role": "user", "content": "Fresh scene:" + fresh})
    return kept


def project(conv: Conversation, forgotten: int, dropped: set[int]) -> View:
    """Project the retained prefix and complete suffix. Keep the source and picture files intact."""
    starts = turn_starts(conv.messages)
    prefix = starts[0] if starts else len(conv.messages)
    if forgotten:
        if forgotten >= len(starts):
            raise ValueError("Cannot discard the most recent turn")
        offset = starts[forgotten] - prefix
    else:
        offset = 0
    messages = conv.messages[:prefix] + conv.messages[prefix + offset:]
    turns = [n - offset for n in starts[forgotten:]]
    images = [part["_picture"] for m in messages if isinstance(m["content"], list)
              for part in m["content"] if "_picture" in part and part["_picture"] not in dropped]
    size = sum(conv.pictures[n].wire_size for n in images)
    count = len(images)
    removed = []
    if count > conv.images_max or size > conv.bytes_max:
        for n in images:
            if count <= conv.images_low and size <= .7 * conv.bytes_max:
                break
            pic = conv.pictures[n]
            if not pic.pinned:
                removed.append(n)
                size -= pic.wire_size
                count -= 1
        if count > conv.images_max or size > conv.bytes_max:
            raise ValueError("Pinned pictures exceed the configured picture window")
    skip = dropped.union(removed)
    for i, m in enumerate(messages):
        if (m["role"] == "assistant" and isinstance(m["content"], str)
                and "<tool_call>" in m["content"] and m["content"].count("</parameter>") > m["content"].count("<parameter=")):
            # Avoid feeding invalid decoder loops back as examples. Parsed calls
            # and their results stay paired, and the on-disk transcript is intact.
            messages[i] = dict(m, content="" if m.get("tool_calls") else "[Malformed tool call omitted]")
        if isinstance(m["content"], list):
            messages[i] = dict(m, content=[
                {"type": "text", "text": f"[picture {p['_picture']} removed. Use observe_scene for new views.]"}
                if p.get("_picture") in skip else
                {k: v for k, v in p.items() if not k.startswith("_")} for p in m["content"]
            ])
    return View(messages, turns, [n for n in images if n not in skip], removed)
