import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import decision_report as report
    from pickup_progress import show_event
finally:
    sys.path.pop(0)


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.native = self.root / "native"
        self.batch = self.root / "experiment" / "task0"
        self.batch.mkdir(parents=True)

    def example(self, group, *, layout=10, score=20):
        run = self.root / f"run_{group}"
        (self.batch / f"{group}.log").write_text(f"[运行目录] {run}\n[本地诊断] test\n")
        episode = run / "results" / "test"
        episode.mkdir(parents=True)
        record = dict(task="task", seed=0, layout=layout, instruction="move", success=False,
                      step=12, turns=2, seconds=5, end="turn_limit", settings=dict(model="demo"))
        (episode / "result.json").write_text(json.dumps(record))
        (episode / "events.jsonl").write_text("")
        (episode / "transcript.json").write_text("[]")
        folder = self.native / "task/RuaHarness/arx_x5/0_sample" / run.name
        folder.mkdir(parents=True)
        verdict = dict(eval_time=1, score=score, success_rate=0,
                       details={"0": dict(layout_id=layout, score=.2, success=False)})
        (folder / "_result.json").write_text(json.dumps(verdict))
        for camera in report.CAMERAS:
            (folder / f"episode_0_cam_{camera}_fail.mp4").touch()
        return folder

    def test_placement_release_and_no_step_repeat_are_not_success(self):
        events = [{"kind": "decision", "step": 42, "name": "place_object", "error": "Blocked: contact"},
                  {"kind": "decision", "step": 42, "name": "place_object", "error": None},
                  {"kind": "place", "status": "released_unverified"},
                  {"kind": "pinch_graspgenx", "status": "unavailable"},
                  {"kind": "robot_call_start", "name": "wait", "dry_run": False}]
        messages = [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "verify_placement"}}]},
                    {"role": "tool", "tool_call_id": "1", "content": '{"relation_verified":null}'}]
        stats = report.metrics(events, messages)
        self.assertEqual(stats["placement_checks"], {"unknown": 1, "yes": 0, "no": 0})
        self.assertEqual(stats["graspgenx"], {"unavailable": 1})
        for key in ("releases", "blocked", "no_step_repeats", "waits", "failures"):
            self.assertEqual(stats[key], 1)

    def test_pinch_and_rim_have_distinct_contact_fields(self):
        with redirect_stdout(io.StringIO()) as out:
            show_event(dict(kind="pinch_contact", pad_overlap_m=.014, width_m=.035))
            show_event(dict(kind="rim_contact", estimated_depth_m=.006, width_m=.003))
            show_event(dict(kind="pinch_graspgenx", status="unavailable", error="772 MiB short"))
            show_event(dict(kind="pinch_candidates", selected="vertical"))
        for item in ("14.0 mm", "6.0 mm", "772 MiB short", "vertical"):
            self.assertIn(item, out.getvalue())

    def test_partial_and_different_layouts(self):
        self.example("A")
        with patch.object(report, "video", return_value=2):
            result = report.report(self.batch.parent, ["A", "B"], self.native)
            self.assertEqual(result["pending"], ["task0/B.log"])
            row, = result["runs"]
            self.assertEqual((row["score"], row["success"], row["profile"]), (20, False, "guided"))
            self.assertTrue(row["local_instruction"])
            self.example("B", layout=11)
            with self.assertRaisesRegex(ValueError, "布局"):
                report.report(self.batch.parent, ["A", "B"], self.native)

    def test_inconsistent_verdict(self):
        self.example("B", score=100)
        with self.assertRaisesRegex(ValueError, "评测器"):
            report.collect(self.batch / "B.log", self.native)

    def test_reject_service_failures_and_missing_adapter(self):
        self.example("B")
        log = self.batch / "B.log"
        episode = self.root / "run_B/results/test/result.json"
        record = json.loads(episode.read_text())
        for turns, end in [(0, "turn_limit"), (1, "gateway_error"), (2, "error")]:
            episode.write_text(json.dumps(dict(record, turns=turns, end=end)))
            with self.assertRaisesRegex(ValueError, "不能计分"):
                report.collect(log, self.native)
        episode.write_text(json.dumps(record))
        log.write_text(log.read_text() + "[LoRA] /path/a\n")
        (self.root / "run_B/model-server.log").write_text("[LoRA active] /path/ab\n")
        with self.assertRaisesRegex(ValueError, "LoRA"):
            report.collect(log, self.native)

    def test_wrong_profile(self):
        self.example("D")
        log = self.batch / "D.log"
        log.write_text(log.read_text() + "[决策模型] session  ·  lean\n")
        with self.assertRaisesRegex(ValueError, "实际模式"):
            report.collect(log, self.native)

    @unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "requires FFmpeg")
    def test_video_export_and_sync_validation(self):
        folder = self.example("C")
        a, b, c = sorted(folder.glob("*.mp4"))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=s=160x120:r=10:d=0.3", "-threads", "1", "-y", str(a)], check=True)
        for path in b, c:
            shutil.copyfile(a, path)
        row = report.collect(self.batch / "C.log", self.native)
        self.assertEqual(row["video_seconds"], .3)
        self.assertEqual(report.probe(row["video"]), (3, 10, 1440, 720, "h264", "yuv420p"))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            report.video([a, b, Path(row["video"])], self.batch)
