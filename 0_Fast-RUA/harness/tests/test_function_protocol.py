"""Offline transport checks with no model, task, or simulator dependencies."""
import importlib.util
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.context_manager.history import project
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.managed_actions import ManagedActions


class ProtocolTests(TestCase):
    @staticmethod
    def rules():
        path = Path(__file__).resolve().parents[1] / "services/function_generation.py"
        spec = importlib.util.spec_from_file_location("function_generation", path)
        rules = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rules)
        return rules

    def test_managed_generation_uses_local_special_tokens_and_greedy_decoding(self):
        tokenizer = Mock()
        tokenizer.token_to_id.side_effect = {"<|im_end|>": 31, "<|endoftext|>": 11}.get
        tokenizer.encode.side_effect = lambda s, **kw: Mock(ids=[44] if s == "</tool_call>" else list(s.encode()))
        config = self.rules().managed_config(tokenizer, ["pick_object", "find_objects"])
        self.assertEqual(config["eos_token_id"], [31, 11, 44])
        self.assertEqual(config["pad_token_id"], 11)
        self.assertFalse(config["do_sample"])
        self.assertTrue(config["use_cache"])
        self.assertEqual(set(config["_tool_prefixes"]), {"pick_object", "find_objects"})
        tokenizer.token_to_id.side_effect = lambda _: None
        with self.assertRaisesRegex(ValueError, "chat end"):
            self.rules().managed_config(tokenizer, [])

    def test_header_accepts_exactly_the_current_names_including_shared_prefixes(self):
        header = self.rules().ToolHeader

        def encode(text):
            # A token spanning '=' and the first part of a name, as in Fast-RUA.
            return list(text.encode().replace(b"=pick", b"\x80"))

        names = ["pick_object", "pick_and_place", "measure_object", "recover"]
        for active in (names, ["pick_and_place", "recover"], names):
            rule = header(active, encode, prompt_length=0)
            paths = [encode(f"<tool_call>\n<function={name}>\n") for name in active]
            for path in paths:
                for i in range(len(path)):
                    expected = {p[i] for p in paths if p[:i] == path[:i]}
                    self.assertEqual(set(rule.allowed(path[:i])), expected)
                self.assertIsNone(rule.allowed(path))
            with self.assertRaises(ValueError):
                rule.allowed(encode("<tool_call>\n<function=robot>\n"))
        with self.assertRaises(ValueError):
            header([], encode, prompt_length=0)

    def test_header_masks_only_the_generated_prefix_and_preserves_logit_values(self):
        prompt = [900, 901]
        rule = self.rules().ToolHeader(["pick_object", "pick_and_place", "place_object"],
                                       lambda text: list(text.encode()), len(prompt))
        inputs = np.array([prompt + list(f"<tool_call>\n<function={prefix}".encode())
                           for prefix in ("pick_", "place")])
        scores = np.arange(256, dtype=np.float32).reshape(2, 128)
        expected = np.full_like(scores, -np.inf)
        for row, choices in enumerate((b"oa", b"_")):
            expected[row, list(choices)] = scores[row, list(choices)]
        np.testing.assert_array_equal(rule(inputs, scores), expected)

    def test_header_leaves_arguments_free_even_when_other_headers_are_longer(self):
        rule = self.rules().ToolHeader(["python", "pick_and_place"],
                                       lambda text: list(text.encode()), prompt_length=0)
        for suffix in ("", "<p", "<parameter=code>\nrobot.look()"):
            inputs = np.array([list(("<tool_call>\n<function=python>\n" + suffix).encode())])
            scores = np.arange(128, dtype=np.float32).reshape(1, 128)
            expected = scores.copy()
            np.testing.assert_array_equal(rule(inputs, scores), expected)

    def test_closed_empty_schema_cannot_hallucinate_fields(self):
        encode = lambda text: list(text.encode())
        rule = self.rules().ToolHeader(["observe_scene", "scan_scene"], encode, 0,
                                       no_arguments={"observe_scene"})
        prefix = "<tool_call>\n<function=observe_scene>\n"
        for token in "</function>\n</tool_call>":
            self.assertEqual(rule.allowed(encode(prefix)), [ord(token)])
            prefix += token
        self.assertIsNone(rule.allowed(encode(prefix)))
        self.assertIsNone(rule.allowed(encode("<tool_call>\n<function=scan_scene>\n")))

    def test_generation_keeps_original_stops_and_permits_valid_transitions(self):
        rules = self.rules()
        def encode(text):
            return [1200] if text == "</tool_call>" else list(text.encode())
        original = dict(eos_token_id=[42], bad_words_ids=[[999]])
        cfg = rules.one_function(original, encode)
        self.assertEqual(original, dict(eos_token_id=[42], bad_words_ids=[[999]]))
        self.assertEqual(cfg["eos_token_id"], [42, 1200])
        self.assertIn(encode("</parameter>\n</parameter"), cfg["bad_words_ids"])
        self.assertNotIn(encode("</parameter>\n</function"), cfg["bad_words_ids"])
        with self.assertRaises(ValueError):
            rules.one_function({}, lambda s: [1, 2])

    def test_ban_only_distinct_tag_prefix_and_reset_after_unpause(self):
        g = Gateway("http://127.0.0.1:1/v1", "local", "mock")
        self.addCleanup(g.close)
        def encode(text):
            return [1200] if text == "</tool_call>" else list(text.encode())
        names = ["measure_object", "inspect_object", "pick_object", "pick_and_place"]
        config = self.rules().one_function({"bad_words_ids": [[999]]}, encode, names)
        g.local_tool_config = json.dumps(config)
        def request(active):
            tools = [{"function": {"name": n}} for n in active]
            result = json.loads(g.body([], tools)["generation_config"])
            self.assertNotIn("_tool_prefixes", result)
            self.assertIn([999], result["bad_words_ids"])
            self.assertEqual(result["eos_token_id"], [1200])
            return result["bad_words_ids"]
        self.assertEqual(request(names), config["bad_words_ids"])
        bans = request(["inspect_object", "pick_and_place"])
        self.assertIn(encode("<function=m"), bans)
        self.assertIn(encode("<function=pick_o"), bans)
        for allowed in ("inspect_object", "pick_and_place"):
            tag = encode(f"<function={allowed}>")
            self.assertFalse(any(tag[:len(b)] == b for b in bans))
        self.assertEqual(request(names), config["bad_words_ids"])

    def test_placeholder_does_not_reenable_a_paused_query(self):
        h = Mock()
        router = ManagedActions(h, h.dispatch, {}, Mock())
        for _ in range(2):
            router.loop.record_measurement("measure_object", {}, "NotFound", 4, 2)
        router.loop.refreshed(4)
        self.assertEqual(router.resolve_name("function", '{"object_id":7}'), "function")
        self.assertEqual(router.resolve_name("function", '{"text":"part"}'), "find_objects")
        h.dispatch.assert_not_called()

    def test_worker_guards_apply_to_rpc_calls_and_reset_even_on_error(self):
        h = Mock()
        router = ManagedActions(h, h.dispatch, {}, Mock())
        router.worker_dispatch("goto", ("left",), {"dry_run": True})
        h.dispatch.assert_called_once()
        with self.assertRaises(RuntimeError), router.python_scope("articulation"):
            router.worker_dispatch("goto", ("left",), {})
            raise RuntimeError("interrupted cell")
        self.assertIsNone(router.motion)
        for name, kw in (("goto", {}), ("goto", {"dry_run": "true"}), ("gripper", {"dry_run": True})):
            with self.assertRaises(CallFailed):
                router.worker_dispatch(name, ("left",), kw)
        for _ in range(2):
            router.loop.record("pick_object", {}, "error")
            router.loop.record_measurement("measure_object", {}, "error", 4, 2)
        router.loop.refreshed(4)
        with router.python_scope("contact"):
            for name in ("home", "rim_pick", "pick_object", "measure"):
                with self.assertRaises(CallFailed):
                    router.worker_dispatch(name, ("left",), {})
        self.assertEqual(h.dispatch.call_count, 2)

    def test_only_local_launcher_enables_grammar(self):
        g = Gateway("http://127.0.0.1:1/v1", "", "mock")
        self.addCleanup(g.close)
        self.assertNotIn("generation_config", g.body([], [dict()]))
        g.local_tool_config = json.dumps({"eos_token_id": [3]})
        self.assertIn("generation_config", g.body([], [dict()]))
        self.assertNotIn("generation_config", g.body([], []))

    def test_local_null_arguments_are_only_accepted_when_no_fields_required(self):
        g = Gateway("http://127.0.0.1:1/v1", "", "mock")
        self.addCleanup(g.close)
        router = ManagedActions(Mock(), Mock(), {}, Mock())
        message = {"tool_calls": [{"function": {"name": name, "arguments": "null"}}
                                  for name in ("observe_scene", "scan_scene", "recover", "unknown")]}
        self.assertEqual(g._calls(message, router.functions), message["tool_calls"])
        g.local_tool_config = "{}"
        calls = g._calls(message, router.functions)
        self.assertEqual([c["function"]["arguments"] for c in calls], ["{}", "{}", "null", "null"])
        self.assertEqual(message["tool_calls"][0]["function"]["arguments"], "null")

    def test_malformed_no_motion_raw_reply_preserved(self):
        h = Mock()
        router = ManagedActions(h, h.dispatch, {}, Mock())
        malformed = "<tool_call>\n<function=place_object>\n<parameter=arm>\nright\n" + "</parameter>\n" * 30
        hint = router.retry_message(malformed)
        self.assertIn("place_object", hint)
        self.assertNotIn("right", hint)
        self.assertNotIn("untrusted", router.retry_message("<function=untrusted>"))
        h.dispatch.assert_not_called()
        c = Conversation("system")
        c.user("task")
        c.assistant(malformed, [])
        c.user(hint)
        self.assertNotIn("</parameter>", project(c, 0, set()).messages[2]["content"])
        self.assertEqual(c.messages[2]["content"], malformed)
