"""Contracts for the opt-in decision provider, with no weights or simulator."""
import argparse
import base64
import io
import json
import os
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import run_pickup
    import decision_relay as relay
finally:
    sys.path.pop(0)


class RelayTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.request = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Observe"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                    base64.b64encode(b"rgb").decode()}}]}],
            "tools": [{"function": {"name": "observe_scene"}}], "model": "demo", "stream": False,
            "metadata": {"layout": "must not be exposed"},
        }

    def export(self):
        return relay.export_request(self.root, 1, json.dumps(self.request))

    def test_no_metadata_or_noninline_images(self):
        data = self.export()
        self.assertEqual(set(data), {"messages", "tools", "id"})
        ref = data["messages"][0]["content"][-1]["image_url"]["file"]
        self.assertEqual((self.root / ref).read_bytes(), b"rgb")
        self.assertEqual(data, json.loads((self.root / "001.request.json").read_text()))
        self.request["messages"][0]["content"][1]["image_url"]["url"] = "file:///unavailable"
        with self.assertRaises(ValueError):
            self.export()

    def test_reject_duplicate_and_cross_turn_responses(self):
        data = self.export()
        bad = dict(name="observe_scene", id="prior", arguments={})
        with self.assertRaises(ValueError):
            relay.completion(data, bad)
        with self.assertRaises(FileExistsError):
            self.export()
        call = dict(name="observe_scene", arguments={})
        args = ["decision_relay", str(self.root), "--reply", "1", "--call", json.dumps(call)]
        with mock.patch.object(sys, "argv", args):
            relay.main()
            with self.assertRaises(FileExistsError):
                relay.main()
        reply = json.loads((self.root / "001.answer.json").read_text())
        fn = relay.completion(data, reply)["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual(fn, {"name": "observe_scene", "arguments": "{}"})

    def options(self):
        parser = argparse.ArgumentParser()
        run_pickup.add_model_argument(parser, allow_external=True)
        parser.set_defaults(gpu=0, headless=True, model_port=1, sam3_port=2, managed_context=True)
        return parser.parse_args(["--decision-model", "test-model", "--decision-profile", "lean"])

    def test_external_server_uses_no_local_model_or_grammar(self):
        for exchange in (None, self.root / "exchange"):
            args = self.options()
            args.decision_exchange = exchange
            args.no_thinking = not exchange
            with (mock.patch.object(run_pickup, "LINK", self.root),
                  mock.patch.dict(os.environ, RUA_HARNESS_LOCAL_TOOL_CONFIG="stale"),
                  mock.patch.object(run_pickup.sp, "check_output") as tokenizer,
                  mock.patch.object(run_pickup.sp, "Popen") as popen,
                  mock.patch.object(run_pickup, "stop"), tempfile.TemporaryDirectory() as tmp,
                  mock.patch.object(run_pickup.HTTP, "open") as http, redirect_stdout(io.StringIO())):
                popen.return_value.poll.return_value = None
                http.return_value.__enter__.return_value.status = 200
                with run_pickup.local_services(args, Path(tmp)) as (env, services):
                    self.assertEqual([s[-1] for s in services], (["decision-relay"] if exchange else []) + ["sam3"])
                    self.assertNotIn("RUA_HARNESS_LOCAL_TOOL_CONFIG", env)
                    self.assertEqual(env["RUA_HARNESS_MODEL"], "test-model")
                    self.assertEqual(env.get("RUA_HARNESS_REASONING_EFFORT"), None if exchange else "none")
                    self.assertEqual(env["RUA_HARNESS_DECISION_PROFILE"], "lean")
                    tokenizer.assert_not_called()

    def test_preflight_refuses_mixed_settings_or_stale_exchange(self):
        args = self.options()
        args.adapter = Path("adapter")
        with self.assertRaisesRegex(RuntimeError, "adapter"):
            run_pickup.preflight(args)
        args.adapter = None
        args.decision_exchange = self.root
        with self.assertRaisesRegex(RuntimeError, "new directory"):
            run_pickup.preflight(args)
        args.managed_context = False
        with self.assertRaisesRegex(RuntimeError, "managed-context"):
            run_pickup.preflight(args)

    def test_no_thinking_option_reaches_compatible_model_only(self):
        args = self.options()
        args.no_thinking = True
        args.decision_exchange = self.root / "queue"
        with self.assertRaisesRegex(RuntimeError, "no-thinking"):
            run_pickup.preflight(args)
        for effort in ("", "none"):
            actual = subprocess.check_output(
                ["bash", "-c", 'source scripts/env.sh && echo "$RUA_HARNESS_REASONING_EFFORT"'],
                cwd=run_pickup.ROOT, env=dict(PATH=os.defpath, RUA_HARNESS_REASONING_EFFORT=effort), text=True)
            self.assertEqual(actual.strip(), effort)
