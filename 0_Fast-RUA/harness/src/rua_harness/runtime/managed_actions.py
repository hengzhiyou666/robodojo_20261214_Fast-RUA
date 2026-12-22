"""Route model-selected public RGB actions, preserving the baseline worker path."""
from __future__ import annotations

import json
import re
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

from ..kernel.host import CallFailed, Stop
from ..robot.results import Grip, Move
from ..xpl.object_tools import ObjectTools
from .completion import CompletionManager
from .context_manager import TaskProgressManager
from .context_manager.object_memory import common_support_goal
from .context_manager.progress_guard import ProgressGuard
from .context_manager.task_progress import _id
from .decision_loop import DecisionLoopDetector, ObservationWindow
from .task_constraints import task_constraints
from .tool_feedback import correction


_MOTIONS = ("contact", "articulation", "free_space")
_PICKS = ("pick_object", "pick_and_place")
_WORKER_ACTION = {"rim_pick": "pick_object", "place": "place_object", "side_view": "inspect_object",
                  "measure": "measure_object"}


def _worker_arguments(name, args, kwargs):
    """Match the public proxy's positional arguments to object-tool fields."""
    def identifier(index):
        return getattr(args[index], "id", None) if len(args) > index else None

    if name == "measure":
        return {"object_id": identifier(0)}
    if args and name == "side_view":
        return {"arm": args[0], "object_id": identifier(1)}
    if args and name in (*_PICKS, "rim_pick"):
        return dict(arm=args[0], source_id=identifier(1), destination_id=identifier(2),
                    lift_height_m=kwargs.get("lift_height_m"),
                    grasp_mode="rim" if name == "rim_pick" else kwargs.get("grasp_mode", "auto"))
    return {}


class ManagedActions:
    def __init__(self, session, dispatch, counts, event, *, context=None):
        self.session = session
        self.counts = counts
        self.event = event
        self.loop = DecisionLoopDetector()
        self.observations = ObservationWindow()
        self.progress = context.progress if context is not None else TaskProgressManager()
        self.memory = self.progress.memory
        self.memory.enabled = common_support_goal(getattr(session, "instruction", None))
        self.guard = ProgressGuard(task_constraints(getattr(session, "instruction", None)))
        self.robot = context.robot if context is not None else None
        self._dispatch = dispatch
        self.completion = CompletionManager(session, self._counted, event)
        # The worker and function calls share query history and ambiguous IDs.
        self.api = getattr(session, "object_tools", None)
        if isinstance(self.api, ObjectTools):
            self.api.dispatch = self._counted
        else:
            self.api = ObjectTools(session, self._counted)
        self.session.scene_review = self.api.review
        self.functions = self.api.schemas()
        self.active_tools = self.functions
        self.motion = None
        self._cell_attempts = Counter()
        self._cell_evidence = set()
        self.protocol_hint = ""
        self.last_picture = None
        self.last_measurement = None

    def _counted(self, name, args, kwargs):
        self.counts[name] = self.counts.get(name, 0) + 1
        return self._dispatch(name, args, kwargs)

    @contextmanager
    def python_scope(self, motion=None):
        """Only this cell may use the requested special motion primitives."""
        if motion is not None and motion not in _MOTIONS:
            raise ValueError("Invalid special motion.")
        self.motion = motion
        try:
            yield
        finally:
            self.motion = None
            self._cell_attempts.clear()
            self._cell_evidence.clear()

    def worker_dispatch(self, name, args, kwargs):
        """Check actual worker requests, including aliases and saved Python functions."""
        if self.memory.enabled:
            # Python can retain stale objects and issue multiple moves before
            # feedback. Do not let it bypass a pending review or a live enum.
            release = getattr(self.session.manipulation, "last_release", None)
            pending_review = release is not None and release is not self.api.review.release
            if self.memory.active or pending_review:
                if (name in (*_PICKS, "rim_pick", "place", "side_view", "gripper")
                        or name == "goto" and kwargs.get("dry_run") is not True):
                    raise CallFailed("NotExecuted", "Use the listed object tools with current group IDs.")
        if name == "place" and not self.session.manipulation.carries:
            raise CallFailed("NotExecuted", "No saved grasp to place. Review the scene and task.")
        action = _WORKER_ACTION.get(name, name)
        if action in self.paused:
            raise CallFailed("NotExecuted", "Repeated decision paused. Use a different view or search.")
        if name == "home":
            raise CallFailed("NotExecuted", "Use recover with arm and action=home for an empty arm after the task.")
        if self.motion is None and (name == "gripper" or name == "goto" and kwargs.get("dry_run") is not True):
            raise CallFailed("NotExecuted", f"{name} was refused. Use pick_and_place or pick_object with "
                             "grasp_mode, place_object when holding, or recover to open an empty hand. "
                             "Only special motions take a motion parameter alongside code.")
        fields = _worker_arguments(name, args, kwargs)
        if reason := self.guard.reject(action, fields):
            raise CallFailed("NotExecuted", reason)
        if key := self.guard.attempt(action, fields):
            if self._cell_attempts[key] >= 2:
                raise CallFailed("NotExecuted", "Repeated request in one cell. Review the results first.")
            self._cell_attempts[key] += 1
        result = self._dispatch(name, args, kwargs)
        # A cell may legitimately repeat the same Python code to move along
        # a path. Count distinct reached poses, never code or camera steps.
        if self.motion and name == "goto" and isinstance(result, Move):
            if result.moved and result.ok and not result.dry_run and not kwargs.get("dry_run"):
                self._cell_evidence.add(("pose", result.arm, *(round(x, 3) for x in result.at),
                                         *(round(x) for x in result.angles)))
        elif self.motion and name == "gripper" and isinstance(result, Grip):
            if result.steps and not result.refused and not result.halt:
                self._cell_evidence.add(("hand", result.arm, round(result.opening, 2), result.holding))
        if name in ("find", "measure"):
            index, field = (1, "text") if name == "find" else (0, "target")
            query = args[index] if len(args) > index else kwargs.get(field)
            if isinstance(query, str) and query.strip():
                self.api.review.searched(query.strip())
        return result

    @property
    def paused(self):
        # Repeated wrist views are paused by target and arm in ProgressGuard.
        blocked = self.loop.blocked | (self.observations.paused - {"inspect_object"}) | self.guard.paused
        if self.memory.active:
            if self.session.manipulation.carries or not (self.memory.sources and self.memory.destination):
                blocked.update(_PICKS)
            if not self.memory.support_ids:
                blocked.add("verify_placement")
        if not self.session.manipulation.carries:
            blocked.add("place_object")
        if self.loop.measure_paused:
            blocked.add("measure_object")
        return blocked

    def _group_tools(self, actions):
        # Fields with the same name can share references in the static schema.
        # Keep restrictions specific to this operation, frame and session.
        memory = self.memory
        for item in actions:
            fn = item["function"]
            name, params = fn["name"], fn["parameters"]
            props = params["properties"]
            if name == "verify_placement":
                if not memory.active:
                    props.pop("needs_correction", None)
                elif memory.support_ids:
                    props["destination_id"]["enum"] = list(memory.support_ids)
            if not memory.active:
                continue
            if name in _PICKS and memory.sources and memory.destination:
                props["source_id"]["enum"] = list(memory.sources)
                props["destination_id"]["enum"] = [memory.destination]
                if "destination_id" not in params["required"]:
                    params["required"].append("destination_id")
                if memory.side:
                    props["arm"]["enum"] = ["auto", memory.side]
            if name == "inspect_object" and memory.sources and memory.rechecked and memory.destination:
                props["object_id"]["enum"] = list(memory.sources)
                if memory.side:
                    props["arm"]["enum"] = ["auto", memory.side]
            if name == "place_object" and self.session.manipulation.carries:
                if memory.destination:
                    props["destination_id"]["enum"] = [memory.destination]
                else:
                    # Omission uses the preflight goal saved in Carry. Never
                    # re-resolve an old support ID against another object.
                    props.pop("destination_id", None)

    def tools(self, base):
        # Host checks the same block list even if a model ignores the advertised tools.
        actions = [deepcopy(item) for item in self.functions]
        self._group_tools(actions)
        carries = self.session.manipulation.carries
        if carries:
            priority = {"verify_grasp", "place_object", "recover"}
        elif self.review_due:
            priority = {"verify_placement", "observe_scene", "finish"}
        elif self.transfer_ready:
            priority = {"pick_and_place", "pick_object"}
        elif self.loop.measure_paused:
            priority = {"scan_scene", "pick_and_place", "inspect_object", "pick_object", "recover"}
        elif self.loop.restricted:
            priority = {"scan_scene", "inspect_object", "measure_object", "find_objects", "observe_scene"}
        elif self.session.host._things():
            priority = {"pick_and_place", "inspect_object", "pick_object"}
        else:
            priority = {"find_objects", "scan_scene", "observe_scene"}
        paused = self.paused
        extra = deepcopy(base)
        for item in extra:
            function = item["function"]
            function["parameters"]["additionalProperties"] = False
            if function["name"] == "finish":
                function["description"] = ("End after checking the work. The executor handles required "
                                           "final opening and return only for empty hands.")
                status = function["parameters"]["properties"]["status"]
                if not self.unfinished_group:
                    status["enum"].insert(0, "complete")
                status["description"] = (("Group work remains. " if self.unfinished_group else
                                          "Use complete after verifying all requested work. ") +
                                         "Use stuck, no_budget or keep_partial if unable to continue.")
            if function["name"] == "python":
                function["description"] = ("Persistent Python for observations, calculations and high-level "
                                           "operations. Prefer object tools for transfers. Use recover for home.")
                function["parameters"]["properties"]["motion"] = {
                    "type": "string", "enum": list(_MOTIONS),
                    "description": "Only for special goto or gripper motions in this cell, e.g. pushing or joints."}
        available = [f for f in actions + extra if f["function"]["name"] not in paused]
        self.active_tools = sorted(available, key=lambda f: f["function"]["name"] not in priority)
        return self.active_tools

    @property
    def unfinished_group(self):
        return self.memory.repair or (self.memory.active and (
            self.memory.pending or not self.memory.destination or self.occluded
            or not (self.progress.checked or self.review_due)
            or bool(self.session.manipulation.carries)))

    @property
    def stalled(self):
        if (not self.guard.should_stop or self.session.manipulation.carries
                or self.completion.requirements.handoff):
            return False
        # Manual pinches have no saved Carry. Preserve control on uncertain
        # contact as well as a confirmed load, even outside a transfer goal.
        host = self.session.host
        arms = getattr(getattr(host, "rig", None), "arms", ())
        holding = getattr(getattr(host, "driver", None), "holding", None)
        return all(callable(holding) and holding(arm) is False for arm in arms)

    def argument_error(self, name, args):
        why = correction(name, args, self.active_tools)
        return "Invalid arguments: " + why if why else ""

    def resolve_name(self, name, raw):
        """Repair placeholder function tags only for unambiguous sensor queries.

        Never infer a motion, code, a terminal action or an omitted argument.
        Keep the original model output and an explicit repair event for auditing.
        """
        if name not in ("function", "functions"):
            return name
        try:
            args = json.loads(raw)
        except ValueError:
            return name
        # An object_id alone also fits auto-arm inspection. Placeholder tags
        # may only resolve to the original passive read, never move a wrist.
        matches = [n for n in self.api.matching_names(args) if n in {"find_objects", "measure_object"}]
        if len(matches) != 1 or matches[0] in self.paused:
            return name
        self.event(dict(kind="tool_name_resolved", original=name, resolved=matches[0]))
        return matches[0]

    @property
    def occluded(self):
        review = self.api.review
        return bool(review.occlusion and review.frame == (self.session.host.snap.seq, self.session.step))

    @property
    def review_due(self):
        return (self.progress.review_due and not self.session.manipulation.carries
                and not self.occluded and not self.completion.requirements.handoff)

    @property
    def review_hint(self):
        if not self.review_due:
            return ""
        return ("No separate candidates measured. Check for omitted objects and unresolved work in the "
                "latest views. If everything is stable and done, call <function=finish> with status=complete "
                "and summary. If something is missing, search or change viewpoint.")

    @property
    def transfer_ready(self):
        if self.memory.active and not self.memory.destination:
            return False
        return (not self.session.manipulation.carries and len(self.progress.visible_ids) >= 2
                and bool(self.progress.remaining_ids) and not self.occluded)

    @property
    def transfer_hint(self):
        if self.transfer_ready and "pick_and_place" not in self.paused:
            return ("For a requested transfer with identified objects, use <function=pick_and_place> "
                    "with source_id, destination_id and arm=auto. It remeasures both. "
                    "Use the latest visible IDs. Do not remeasure an already checked support.")
        return ""

    @property
    def guidance(self):
        scene_hint = ""
        if self.loop.measure_paused and "scan_scene" not in self.paused:
            scene_hint = ("Same-frame measurement is paused. If an arm blocks the scene, use scan_scene. "
                          "Otherwise use the refreshed IDs or inspect an uncertain target with an empty wrist.")
        elif self.loop.measure_paused:
            scene_hint = "Measurement and scanning paused. Use the refreshed IDs or find_objects."
        return "\n".join(x for x in (self.protocol_hint, self.loop.hint, scene_hint, self.guard.hint) if x)

    def retry_message(self, text):
        # A malformed reply is never executed. Show a trusted schema for a
        # fresh decision and keep the generated argument values out of it.
        prefix = "No valid tool call received. No action was taken. Choose one listed tool."
        match = re.search(r"<function=([a-z_]{1,64})>", text)
        specs = {s["function"]["name"]: s["function"]["parameters"] for s in self.active_tools}
        if not match or match[1] not in specs or match[1] in self.paused:
            return prefix
        name = match[1]
        fields = ", ".join(specs[name]["required"]) or "none"
        return (f"{prefix} If still appropriate use <function={name}>. Required parameters: {fields}. "
                "Close each parameter once, then end with </function> and </tool_call>.")

    def run(self, name, args):
        try:
            if name == "place_object" and not self.session.manipulation.carries:
                raise CallFailed("NotExecuted", "No saved grasp to place. Review the scene and task.")
            if name == "measure_object" and self.loop.measure_paused:
                raise CallFailed("NotExecuted", "Measurement paused on this frame. Use the refreshed IDs "
                                 "or inspect_object to change viewpoint.")
            if name in self.paused:
                raise CallFailed("NotExecuted", "Repeated decision paused. Inspect from a new view or change tool.")
            if error := self.argument_error(name, args):
                return error, error
            if reason := self.guard.reject(name, args):
                raise CallFailed("NotExecuted", reason)
            if name in _PICKS:
                self.memory.select(_id(args.get("source_id")))
            answer = self.api.call(name, args)
            data = json.loads(answer)
            error = None
            if data.get("status") == "unconfirmed_contact":
                error = "Unconfirmed contact. Check the load before moving."
            if name in ("find_objects", "scan_scene") and not data["objects"]:
                error = "No measured instances. Inspect the image and change the search."
            return answer, error
        except CallFailed as exc:
            error = f"{exc.kind}: {exc}"
            return error, error
        except Stop as exc:
            return str(exc), None

    def feedback(self, name, args, error, turn, before, has_image):
        """A rejection can end a cell before its requested look() runs."""
        # Give the decoder concrete tags from the trusted schema. Do not infer an
        # action from an unknown verb, or copy raw arguments into the system text.
        self.protocol_hint = ""
        invalid = bool(error and error.startswith(("Invalid arguments: ", "Invalid call: ")))
        if invalid and error.startswith("Invalid arguments: "):
            self.protocol_hint = correction(name, args, self.active_tools) or "Send one tool with valid named parameters."
        elif invalid:
            self.protocol_hint = "Send exactly one listed tool per turn. The previous calls were not executed."
        progress = False
        if not error:
            if name in {"pick_object", "pick_and_place", "place_object", "inspect_object"}:
                progress = self.session.step != before
            elif name in {"find_objects", "measure_object", "verify_placement", "scan_scene"}:
                seq = self.session.host.snap.seq
                progress = seq != self.last_measurement
                self.last_measurement = seq
            elif name == "recover" and args.get("action") in ("open", "home", "release_here"):
                progress = self.session.step != before
        refreshed = None
        reason = None
        # Malformed calls are not failed sensor reads. They must never trigger
        # a wrist move, a search, or a release review.
        if not invalid and not self.session.over:
            host = self.session.host
            review = self.api.review
            self.loop.record_measurement(name, args, error, host.snap.seq, len(host._things()))
            release = self.session.manipulation.last_release
            if release is not None and release is not review.release:
                review.new_release(release)
                reason = "release"
            elif self.loop.needs_refresh:
                reason = "stalled measurements"
            if reason:
                try:
                    refreshed = review.refresh(self.api, reason, args.get("object_id"))
                    has_image = True
                except Stop:
                    return None
                if self.loop.needs_refresh:
                    self.loop.refreshed(host.snap.seq)
                self.last_measurement = host.snap.seq
        if error and not invalid and not has_image and not self.session.over:
            # Don't flood the window with duplicate views of a stationary arm.
            seq = self.session.host.snap.seq
            if seq != self.last_picture:
                try:
                    self._counted("look", ("all",), {"tile": True})
                    self.last_picture = seq
                except (CallFailed, Stop) as exc:
                    self.event(dict(kind="recovery_view_unavailable", error=str(exc)))
        if not self.session.over:
            review = self.api.review
            self.progress.update(name, args, error, self.session, review,
                                 missing=self.robot.missing_ids if self.robot is not None else ())
            evidence = set()
            if self.memory.active:
                evidence.update(self.memory.evidence)
            elif self.progress.visible_ids:
                evidence.update(self.guard.observations(self.session.host._things(), self.progress.visible_ids))
            if name == "python":
                evidence.update(self._cell_evidence)
            self.guard.record(name, args, error, carrying=bool(self.session.manipulation.carries),
                              released=reason == "release", evidence=evidence,
                              checked=self.memory.rechecked if self.memory.active else self.progress.checked,
                              attempts=self._cell_attempts if name == "python" else ())
            if name == "python":
                progress = self.guard.stalled == 0
            if self.memory.active:
                self.event(dict(kind="group_progress", turn=turn, sources=self.memory.sources,
                                support_ids=self.memory.support_ids, destination=self.memory.destination,
                                rechecked=self.memory.rechecked, pending=self.memory.pending,
                                stalled=self.guard.stalled))
            self.observations.record(name, self.progress.visible_ids,
                                     frame=self.session.host.snap.seq,
                                     carrying=bool(self.session.manipulation.carries), occluded=self.occluded,
                                     checked=self.progress.checked, error=error, released=reason == "release")
        # A failed preflight for one target must not hide grasp tools for
        # other objects, wrists or modes. The guard checks these per attempt.
        if name not in _PICKS or not self.guard.attempt(name, args) or progress:
            self.loop.record(name, args, error, progress)
        if name in self.paused:
            self.protocol_hint = ""
        self.event(dict(kind="decision", turn=turn, name=name, error=error, step=self.session.step,
                        paused=sorted(self.paused), observation_pause=sorted(self.observations.paused),
                        stalled=self.guard.stalled, hint=self.guidance))
        return refreshed
