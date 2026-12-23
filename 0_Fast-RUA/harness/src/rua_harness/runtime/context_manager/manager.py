"""One context window per episode. Only the request view can be shortened."""
from __future__ import annotations

from collections import Counter
import re

from ..conversation import Conversation
from ..decision_policy import DecisionProfile
from ..tool_feedback import correction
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


def _allowed_example(section, tools, paused):
    """Use the same live schema checks as the executor, including arm and ID enums."""
    if "<tool_call>" not in section:
        return True
    call = re.search(r"<function=(\w+)>\s*(.*?)</function>", section, re.S)
    if call is None or call[1] in paused:
        return False
    args = dict(re.findall(r"<parameter=(\w+)>\s*([^<>]+?)\s*</parameter>", call[2]))
    return not correction(call[1], args, tools)


def _capabilities(tools):
    """Match the managed card's tool, tool.field and tool.field.choice conditions."""
    available = set()
    for item in tools:
        fn = item["function"]
        name = fn["name"]
        available.add(name)
        for key, spec in fn.get("parameters", {}).get("properties", {}).items():
            available.add(f"{name}.{key}")
            available.update(f"{name}.{key}.{choice}" for choice in spec.get("enum", ()))
    return available


def _current_policy(system, priorities, recovery, tools, paused):
    """Render the current request only. Each 'when' guards one Markdown paragraph."""
    active = [t for t in tools if t["function"]["name"] not in paused]
    available = _capabilities(active)
    hidden = set(paused)
    if tools or "<!-- when " in system:
        main, *examples = system.split("\n### ")
        paragraphs = []
        for block in main.split("\n\n"):
            header, _, text = block.partition("\n")
            rule = re.fullmatch(r"<!-- when ([\w. ]+) -->", header)
            if rule:
                conditions = rule[1].split()
                hidden.update(key.split(".")[0] for key in conditions)
                if available.isdisjoint(conditions):
                    continue
                block = text
            paragraphs.append(block)
        retained = [section for section in examples if _allowed_example(section, active, paused)]
        main = "\n\n".join(paragraphs)
        if not retained:
            main = main.partition("\n## Independent examples\n")[0].rstrip()
        system = "\n### ".join([main, *retained])
        hidden.difference_update(available)

    # State hints may outlive a temporary tool restriction. Preserve the hand
    # state and independent advice, without suggesting a blocked operation.
    def current_hints(hints):
        for line in hints.splitlines():
            arm = re.match(r"- (left|right) \(\w+\) ", line)
            prefix = arm[0] if arm else ""
            sentences = re.split(r"(?<=\.) +", line[len(prefix):])
            advice = " ".join(sentence for sentence in sentences
                              if hidden.isdisjoint(re.findall(r"\b\w+\b", sentence))
                              and ("status=complete" not in sentence or "finish.status.complete" in available))
            if prefix or advice:
                yield (prefix + advice).rstrip()

    lines = [*current_hints(priorities), *current_hints(recovery)]
    if active and paused:
        names = [item["function"]["name"] for item in active]
        lines.append("This turn choose only from " + ", ".join(names) + ".")
    guidance = "\n".join(lines)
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

    def __init__(self, context_window=32768, reserve_output=8192, keep_turns=3, *, profile="guided"):
        self.profile = DecisionProfile(profile)
        self.budget = TokenBudget(context_window, reserve_output)
        if keep_turns < 1:
            raise ValueError("keep_turns must be positive")
        self.keep_turns = keep_turns
        self.robot = RobotContext(advice=self.profile.guided)
        self.progress = TaskProgressManager()
        self.forgotten = 0
        self.dropped: set[int] = set()
        self.clipped_before = 0
        self.stats = {}

    def for_decision(self, conversation: Conversation, actions, base_tools, *, remaining_turns=None):
        """Build the same schema and system message for live and offline decisions."""
        tools = actions.tools(base_tools)
        messages = self.for_prompt(conversation, tools, **self.profile.hints(actions),
                                   paused=actions.paused, remaining_turns=remaining_turns)
        return tools, messages

    def for_prompt(self, conversation: Conversation, tools=(), *, recovery="", paused=(),
                   registered=None, remaining_turns=None, transfer_hint="", review_hint="", next_step="") -> list[dict]:
        if registered is None and tools:
            registered = {t["function"]["name"] for t in tools}.union(paused)
        view = project(conversation, self.forgotten, self.dropped)
        self.dropped.update(view.removed)
        first = view.turns[0] if view.turns else len(view.messages)
        total = self.forgotten + len(view.turns)
        task_state = self.progress.render(advice=self.profile.guided)
        remaining = (f"Decision replies left, including this one: {remaining_turns}."
                     if remaining_turns is not None else "")
        state = "\n".join(t for t in (self.robot.render(), task_state, next_step, remaining) if t)
        system = view.messages[0]
        if self.profile.guided:
            priorities = review_hint or "\n".join(t for t in (self.robot.tool_prompt, transfer_hint) if t)
            instructions, guidance = _current_policy(system["content"], priorities, recovery, tools, paused)
        else:
            # The live tool schema already lists the available actions. Do not
            # suggest which one to use or include XML demonstrations.
            instructions, guidance = system["content"], recovery
            if guidance:
                instructions += "\n" + guidance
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
