"""One context window per episode. Only the request view can be shortened."""
from __future__ import annotations

from collections import Counter

from ..conversation import Conversation
from .budget import TokenBudget
from .history import omit_rejected_calls, project
from .task_progress import TaskProgressManager
from .world_state import RobotContext


class ContextOverflow(ValueError):
    """Even the pinned task and most recent interaction cannot fit."""


def _clip_old_output(text: str) -> str:
    if len(text) <= 1200:
        return text
    return text[:560] + "\n[older output shortened]\n" + text[-560:]


def _current_policy(system, priorities, recovery, tools, paused):
    """Hide examples for paused actions without changing the saved prompt."""
    options = ""
    if tools and paused:
        names = [item["function"]["name"] for item in tools]
        options = "This turn choose only from " + ", ".join(names) + "."
        # Each independent example has its own level-three heading.
        main, *examples = system.split("\n### ")
        retained = [section for section in examples
                    if not any(f"<function={name}>" in section for name in paused)]
        system = "\n### ".join([main, *retained])
        lines = []
        for line in priorities.splitlines():
            label, separator, instruction = line.partition(") ")
            if any(name in instruction for name in paused):
                line = label + separator + "Check the load and choose an available tool."
            lines.append(line)
        priorities = "\n".join(lines)
    guidance = "\n".join(t for t in (priorities, recovery, options) if t)
    return system + ("\n\n" + guidance if guidance else ""), guidance


def _checkpoint(messages, end, forgotten, paused, registered):
    # Function counts describe requests, never outcomes. RobotContext separately
    # records observed errors and gripper feedback. Never replay old coordinates.
    names = (call["function"]["name"] for m in messages[:end] for call in m.get("tool_calls", ()))
    counts = Counter(name for name in names if name not in paused and (registered is None or name in registered))
    kinds = ", ".join(f"{key} x{n}" for key, n in counts.most_common(4))
    counts_text = f" ({kinds})" if kinds else ""
    return (f"Earlier {forgotten} turns archived{counts_text}. "
            "Check current observations before reusing stored positions.")


class ContextManager:
    """Fast-RUA chat completions. Keep signed block protocols on their native path."""

    def __init__(self, context_window=32768, reserve_output=8192, keep_turns=3):
        self.budget = TokenBudget(context_window, reserve_output)
        if keep_turns < 1:
            raise ValueError("keep_turns must be positive")
        self.keep_turns = keep_turns
        self.robot = RobotContext()
        self.progress = TaskProgressManager()
        self.forgotten = 0
        self.dropped: set[int] = set()
        self.clipped_before = 0
        self.stats = {}

    def for_prompt(self, conversation: Conversation, tools=(), *, recovery="", paused=(),
                   registered=None, remaining_turns=None, transfer_hint="", review_hint="") -> list[dict]:
        if registered is None and tools:
            registered = {t["function"]["name"] for t in tools}.union(paused)
        view = project(conversation, self.forgotten, self.dropped)
        self.dropped.update(view.removed)
        first = view.turns[0] if view.turns else len(view.messages)
        total = self.forgotten + len(view.turns)
        task_state = self.progress.render()
        remaining = (f"Decision replies left, including this one: {remaining_turns}."
                     if remaining_turns is not None else "")
        state = "\n".join(t for t in (self.robot.render(), task_state, remaining) if t)
        system = view.messages[0]
        priorities = review_hint or "\n".join(t for t in (self.robot.tool_prompt, transfer_hint) if t)
        instructions, guidance = _current_policy(system["content"], priorities, recovery, tools, paused)
        view.messages[0] = dict(system, content=instructions)
        limit = self.budget.input_limit

        def build():
            # Archive whole turns, never separate a call, its outputs and attached pictures.
            cut = view.turns[self.forgotten - previous] if view.turns else first
            prompt = view.messages[:first] + omit_rejected_calls(view.messages[cut:], paused, registered)
            if self.forgotten:
                end = cut + len(conversation.messages) - len(view.messages)
                note = _checkpoint(conversation.messages, end, self.forgotten, paused, registered)
                prompt.insert(first, {"role": "user", "content": note})
            if state:
                prompt.append({"role": "user", "content": state})
            return prompt

        previous = self.forgotten
        if recovery and len(view.turns) > self.keep_turns:
            # Suppress stale failed examples without editing the full transcript.
            self.forgotten = total - self.keep_turns
        prompt = build()
        before = self.budget.estimate(prompt, tools)
        if before > limit:
            self.clipped_before = max(self.clipped_before, total - self.keep_turns)
        if self.clipped_before > previous:
            stop = view.turns[self.clipped_before - previous]
            for i in range(first, stop):
                m = view.messages[i]
                if m["role"] == "tool":
                    view.messages[i] = dict(m, content=_clip_old_output(m["content"]))
            prompt = build()
        estimate = self.budget.estimate(prompt, tools)
        if estimate > limit:
            # Reclaim headroom to avoid invalidating the prefix again on the next small turn.
            while self.forgotten < total - 1:
                if estimate <= limit and (estimate <= .85 * limit or total - self.forgotten <= self.keep_turns):
                    break
                self.forgotten += 1
                prompt = build()
                estimate = self.budget.estimate(prompt, tools)
        if estimate > limit:
            raise ContextOverflow(f"Protected input needs ~{estimate} tokens, budget {limit}")
        sent_ids = (view.images if self.forgotten == previous else
                    project(conversation, self.forgotten, self.dropped).images)
        self.stats = dict(input_limit=limit, before=before, estimated=self.budget.record_request(prompt, tools),
                          archived=self.forgotten, newly_archived=self.forgotten - previous,
                          clipped_before=self.clipped_before, image_ids=sent_ids,
                          images_removed=view.removed, robot_state=state, tool_prompt=guidance,
                          task_progress=task_state, replies_left=remaining_turns)
        return prompt

    def update_token_info(self, usage):
        self.budget.update_token_info(usage)
