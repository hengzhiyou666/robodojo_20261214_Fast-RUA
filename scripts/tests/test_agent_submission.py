"""Submission checks with synthetic frames and files. No model service or simulator."""
import asyncio
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

scripts = Path(__file__).resolve().parents[1]
original = sys.path[:]
try:
    sys.path.insert(0, str(scripts))
    import agent_submission as agent
finally:
    sys.path[:] = original


class DeploymentChecks(unittest.TestCase):
    def test_freeze_refuses_overwrite_and_check_rejects_drift(self):
        snapshot = dict(model="qwen3.5-4b", vision="full", anyplace={}, tools={"schema_sha256": "before"})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"RUA_HARNESS_DEPTH": "1"},
                                                             clear=True):
            path = Path(tmp) / "manifest.json"
            with (patch.object(agent, "manifest", return_value=(snapshot, {})),
                  patch.object(sys, "argv", ["agent", "freeze", str(path), "--model", snapshot["model"]])):
                agent.main()
                self.assertNotIn("RUA_HARNESS_DEPTH", os.environ)
                with self.assertRaises(FileExistsError):
                    agent.main()
                sys.argv[:] = ["agent", "check", str(path)]
                agent.main()
                with patch.dict(os.environ, {"RUA_ANYPLACE_ENABLED": "1"}):
                    with self.assertRaisesRegex(RuntimeError, "AnyPlace opt-in"):
                        agent.main()
                snapshot["tools"]["schema_sha256"] = "after"
                with self.assertRaisesRegex(RuntimeError, "schema_sha256"):
                    agent.main()

    def test_default_vision_never_quietly_degrades(self):
        with patch.dict(os.environ, {"RUA_GRASPGENX_ROOT": "", "RUA_DA3_ROOT": "somewhere"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "silent fallback"):
                agent.vision_assets("full")
            env, assets = agent.vision_assets("sam3")
            self.assertEqual(env.pop("RUA_GRASP_BACKGROUND_COLLISION"), "0")
            self.assertFalse(any(env.values()))
            self.assertIn("sam3", assets)
        with self.assertRaisesRegex(RuntimeError, "Missing deployment file"):
            agent.file_hash(Path("/nonexistent/weights"))

    def test_grasp_background_hard_check_can_be_reenabled(self):
        with patch.dict(os.environ, {"RUA_GRASP_BACKGROUND_COLLISION": "1"}, clear=True):
            env, _ = agent.vision_assets("sam3")
            self.assertEqual(env["RUA_GRASP_BACKGROUND_COLLISION"], "1")
            os.environ["RUA_GRASP_BACKGROUND_COLLISION"] = "invalid"
            with self.assertRaisesRegex(RuntimeError, "must be 0 or 1"):
                agent.vision_assets("sam3")

    def test_anyplace_requires_explicit_opt_in_and_complete_assets(self):
        with patch.dict(os.environ, {"RUA_ANYPLACE_PYTHON": "/ignored"}, clear=True):
            self.assertEqual(agent.anyplace_assets(), ({"RUA_ANYPLACE_ENABLED": "0"}, {}))
            os.environ["RUA_ANYPLACE_ENABLED"] = "1"
            with self.assertRaisesRegex(RuntimeError, "RUA_ANYPLACE_ROOT"):
                agent.anyplace_assets()
            os.environ["RUA_ANYPLACE_ROOT"] = "/missing"
            with self.assertRaisesRegex(RuntimeError, "RUA_ANYPLACE_CHECKPOINT"):
                agent.anyplace_assets()
            os.environ["RUA_ANYPLACE_CHECKPOINT"] = "/missing/model.pth"
            with self.assertRaisesRegex(RuntimeError, "official AnyPlace source"):
                agent.anyplace_assets()

    def test_ports_are_isolated(self):
        with self.assertRaisesRegex(RuntimeError, "distinct ports"):
            agent.check_ports(NS(port=18700, model_port=18080, sam3_port=18700))

    def test_service_loss_stops_policy(self):
        server = NS(serve_forever=lambda: asyncio.sleep(30))
        with self.assertRaisesRegex(RuntimeError, "service exited: sam3"):
            asyncio.run(agent.supervise(server, [(NS(poll=lambda: 1), 1, None, "sam3")]))

    @unittest.skipUnless(agent.POLICY.is_file(), "Needs installed policy environment")
    def test_serve_passes_frozen_model_and_ports_to_adapter(self):
        source = """
import sys, os, tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0, sys.argv[1])
import agent_submission as agent
from rua_harness.runtime.episode import Settings
args = NS(host="127.0.0.1", port=18311, gpu=1, model_port=18312, sam3_port=18313)
data = dict(model="qwen3.5-4b", vision="sam3", tools={"generation_sha256": agent.fingerprint({})})
@contextmanager
def local_services(a, directory):
    assert directory.is_dir() and a.managed_context and a.headless
    yield dict(RUA_HARNESS_MODEL=str(agent.launch.model_path(a)),
               RUA_HARNESS_LOCAL_TOOL_CONFIG="{}"), []
async def check_server(server, _):
    settings = Settings.from_config(server.model.host.cfg)
    assert settings.model.endswith("Qwen3.5-4B") and settings.managed_context
    assert settings.api_base.endswith(":18312/v1") and settings.sam3_url.endswith(":18313")
    assert server.config.port == 18311 and os.getenv("RUA_ANYPLACE_ENABLED") == "0"
    assert not os.getenv("RUA_DA3_ROOT") and not os.getenv("RUA_GRASPGENX_ROOT")
vision, _ = agent.vision_assets("sam3")
vision["RUA_ANYPLACE_ENABLED"] = "0"
with (tempfile.TemporaryDirectory() as tmp, patch.object(agent.launch, "FAST", Path(tmp)),
      patch.object(agent, "check_ports"), patch.object(agent, "supervise", check_server),
      patch.object(agent.launch, "local_services", local_services),
      patch("rua_harness.vision.scene.Scene") as scene):
    agent.serve(args, data, vision)
    scene.assert_called_once_with("http://127.0.0.1:18313", oblique_views=True)
"""
        subprocess.run([agent.POLICY, "-IB", "-c", source, str(scripts)], check=True, timeout=30)

    @unittest.skipUnless(agent.POLICY.is_file(), "Needs installed policy environment")
    def test_real_adapters_reject_legacy_and_batch_and_isolate_sessions(self):
        source = """
import sys
sys.path.insert(0, sys.argv[1])
import agent_submission as agent
from types import SimpleNamespace as NS
from RuaHarness.deploy import eval_one_episode_batch
cfg = agent.profile()
agent.check_policy(cfg)
model = agent.strict_model(cfg)
model.host.debug = True
for fn in (lambda: model.update_obs({"extra_info": {"detailed_instruction": "Move."}}),
           lambda: eval_one_episode_batch(NS(num_envs=2), None),
           lambda: model.update_obs_batch([])):
    try:
        fn()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected rejection")
"""
        subprocess.run([agent.POLICY, "-IB", "-c", source, str(scripts)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
