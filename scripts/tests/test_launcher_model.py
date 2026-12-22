"""Exercise model routing without starting inference servers or a simulator."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

# The host also has a ROS package named "scripts". Use the entry points'
# own import path, as for `python3 scripts/run_pickup.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import benchmark_4b
    import run_pickup as launcher
finally:
    sys.path.pop(0)


def tensor_file(path, name):
    header = json.dumps({name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}})
    padded = header.encode() + b" " * (-len(header) % 8)
    path.write_bytes(len(padded).to_bytes(8, "little") + padded + b"\0\0")


class ModelSelectionTests(unittest.TestCase):
    def test_default_preserves_legacy_path_and_tag(self):
        parser = argparse.ArgumentParser()
        launcher.add_model_argument(parser)
        for args in (parser.parse_args([]), SimpleNamespace()):
            self.assertEqual(launcher.model_path(args), launcher.MODEL)
            self.assertEqual(launcher.model_tag(args), "fast_rua_4b")
        qwen = parser.parse_args(["--model", "qwen3.5-4b"])
        self.assertEqual(launcher.model_path(qwen).name, "Qwen3.5-4B")
        self.assertNotEqual(launcher.model_tag(qwen), launcher.model_tag(SimpleNamespace()))

    def test_batch_default_six_and_seventh_opt_in(self):
        for flags, tasks in (([], benchmark_4b.TASKS), (["--tasks", "hang_mugs"], ["hang_mugs"])):
            with (patch.object(sys, "argv", ["benchmark_4b", "--model", "qwen3.5-4b",
                                             "--layouts", "10", "--check", *flags]),
                  patch.object(benchmark_4b, "preflight") as preflight,
                  patch.object(benchmark_4b, "plan_for", return_value=[]) as plan,
                  redirect_stdout(io.StringIO())):
                benchmark_4b.main()
                self.assertEqual(preflight.call_args.args[0].model, "qwen3.5-4b")
                self.assertEqual([c.args[0] for c in plan.call_args_list], list(tasks))
        self.assertEqual(len(benchmark_4b.TASKS), 6)

    def test_client_server_and_tool_tokenizer_use_same_checkpoint(self):
        for key, model in launcher.MODELS.items():
            args = SimpleNamespace(model=key, gpu=0, headless=True, model_port=1,
                                   sam3_port=2, managed_context=True)
            with (self.subTest(model=key), TemporaryDirectory() as tmp,
                  patch.object(launcher, "LINK", Path(tmp)),
                  patch.object(launcher.sp, "check_output", return_value="{}") as tokenizer,
                  patch.object(launcher.sp, "Popen") as popen,
                  patch.object(launcher, "stop"),
                  patch.object(launcher.HTTP, "open") as http,
                  patch.dict(os.environ, MODEL_PATH="stale", RUA_HARNESS_MODEL="stale"),
                  redirect_stdout(io.StringIO())):
                popen.return_value.poll.return_value = None
                http.return_value.__enter__.return_value.status = 200
                with launcher.local_services(args, Path(tmp)) as (env, _):
                    self.assertEqual(env["RUA_HARNESS_MODEL"], str(model))
                    self.assertEqual(env["MODEL_PATH"], str(model))
                    self.assertEqual(tokenizer.call_args.args[0][-1], str(model))
                    command = popen.call_args_list[0].args[0]
                    self.assertEqual(command[command.index("serve") + 1], str(model))
                    self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
                    self.assertEqual(command[command.index("--reasoning") + 1], "off")

    def test_env_script_preserves_launcher_selection_and_defaults(self):
        for key, model in launcher.MODELS.items():
            env = {"PATH": os.defpath}
            if key != launcher.DEFAULT_MODEL:
                env["MODEL_PATH"] = str(model)
            actual = subprocess.check_output(
                ["bash", "-c", 'source scripts/env.sh && echo "$RUA_HARNESS_MODEL"'],
                cwd=launcher.ROOT, env=env, text=True)
            self.assertEqual(actual.strip(), str(model))

    def test_adapter_is_bound_only_to_the_managed_model_server(self):
        adapter = Path("/local/run/adapter")
        args = SimpleNamespace(model="qwen3.5-4b", adapter=adapter, gpu=0, headless=True,
                               model_port=1, sam3_port=2, managed_context=True)
        with (TemporaryDirectory() as tmp, patch.object(launcher, "LINK", Path(tmp)),
              patch.object(launcher.sp, "check_output", return_value="{}"),
              patch.object(launcher.sp, "Popen") as popen, patch.object(launcher, "stop"),
              patch.object(launcher.HTTP, "open") as http, redirect_stdout(io.StringIO())):
            popen.return_value.poll.return_value = None
            http.return_value.__enter__.return_value.status = 200
            with launcher.local_services(args, Path(tmp)) as (env, _):
                model, sam3 = popen.call_args_list
                self.assertEqual(model.kwargs["env"]["RUA_HARNESS_MODEL_ADAPTER"], str(adapter))
                self.assertNotIn("RUA_HARNESS_MODEL_ADAPTER", sam3.kwargs["env"])
                self.assertNotIn("RUA_HARNESS_MODEL_ADAPTER", env)
                self.assertEqual(env["MODEL_PATH"], str(launcher.MODELS[args.model]))
                self.assertEqual(launcher.model_tag(args), "qwen3_5_4b_lora")

    def test_single_file_truncation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "model.safetensors"
            tensor_file(file, "p")
            launcher.check_weights(root)
            file.write_bytes(file.read_bytes()[:-1])
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                launcher.check_weights(root)

    def test_index_requires_all_shards_and_matching_tensors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "x.safetensors", "b": "y.safetensors"}}))
            tensor_file(root / "x.safetensors", "a")
            with self.assertRaisesRegex(RuntimeError, "y.safetensors"):
                launcher.check_weights(root)
            tensor_file(root / "y.safetensors", "wrong")
            with self.assertRaisesRegex(RuntimeError, "missing tensors"):
                launcher.check_weights(root)
            tensor_file(root / "y.safetensors", "b")
            launcher.check_weights(root)
            for mapping in ({}, {"key": "../not-a-shard.safetensors"}):
                index.write_text(json.dumps({"weight_map": mapping}))
                with self.assertRaisesRegex(RuntimeError, "Invalid weight index"):
                    launcher.check_weights(root)
