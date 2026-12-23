"""CPU regression checks of the held-out decision evaluator."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from evaluate import METRICS, assert_disjoint, rows_and_hash, score, score_action, summarize
from rua_harness.xpl.object_tools import ObjectTools


def row_for(name, arguments, *, tools=None, observed=(12, 17, 21)):
    return dict(id="sample", images=[], tools=ObjectTools.schemas() if tools is None else tools,
                messages=[dict(role="user", content="Use the current scene and move the object."),
                          dict(role="assistant", content="", tool_calls=[
                              dict(type="function", function=dict(name=name, arguments=arguments))])],
                meta=dict(episode="scene-1", family="transfer", phase="execute", observed_ids=list(observed)))


def xml(name, **args):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.expected = dict(source_id=12, destination_id=17, arm="auto", grasp_mode="auto", relation="on")
        self.row = row_for("pick_and_place", self.expected)

    def test_valid_explicit_defaults_and_equivalent_omissions(self):
        self.assertEqual(score(xml("pick_and_place", **self.expected), self.row)["outcome"], "exact")
        result = score(xml("pick_and_place", source_id="12", destination_id="17"), self.row)
        self.assertTrue(result["essential"])
        self.assertEqual(result["arguments"]["source_id"], 12)
        self.assertFalse(result["exact"])

    def test_native_and_xml_calls_score_identically(self):
        for dest in [17, 21, 99, "missing"]:
            args = dict(self.expected, destination_id=dest)
            call = score_action("pick_and_place", args, self.row)
            parsed = score(xml("pick_and_place", **args), self.row)
            for key in (*METRICS, "outcome"):
                self.assertEqual(call[key], parsed[key])
        self.assertFalse(score_action("pick_and_place", [], self.row)["protocol"])

    def test_bad_argument_and_id_classifications(self):
        for id_value, outcome in (("table", "invalid_arguments"), (12, "invalid_arguments"),
                                  (99, "unmeasured_id"), (21, "wrong_arguments")):
            with self.subTest(id_value=id_value):
                result = score(xml("pick_and_place", source_id=12, destination_id=id_value), self.row)
                self.assertEqual(result["outcome"], outcome)
                self.assertFalse(result["essential"])
        other = score(xml("pick_object", source_id=12, destination_id=17), self.row)
        self.assertEqual(other["outcome"], "wrong_tool")

    def test_dynamic_enums_beats_static_schema_and_auto_can_be_unambiguous(self):
        spec = next(s["function"]["parameters"] for s in self.row["tools"]
                    if s["function"]["name"] == "pick_and_place")
        spec["properties"]["destination_id"]["enum"] = [17]
        spec["properties"]["arm"]["enum"] = ["auto", "left"]
        self.assertEqual(score(xml("pick_and_place", source_id=12, destination_id=21), self.row)["outcome"],
                         "invalid_arguments")
        self.assertEqual(score(xml("pick_and_place", source_id=12, destination_id=17, arm="left"),
                               self.row)["outcome"], "equivalent")
        self.assertEqual(score(xml("pick_and_place", source_id=12, destination_id=17, arm="right"),
                               self.row)["outcome"], "invalid_arguments")

    def test_held_arm_relation_and_correction_are_essential(self):
        row = row_for("place_object", dict(arm="left", destination_id=17, relation="inside"))
        self.assertTrue(score(xml("place_object", arm="left", destination_id=17, relation="inside"),
                              row)["essential"])
        self.assertFalse(score(xml("place_object", arm="right", destination_id=17, relation="inside"),
                               row)["essential"])
        self.assertFalse(score(xml("place_object", arm="left", destination_id=17), row)["essential"])
        row = row_for("verify_placement", dict(destination_id=17, needs_correction=True))
        self.assertTrue(score(xml("verify_placement", destination_id=17, needs_correction="True"),
                              row)["exact"])
        self.assertFalse(score(xml("verify_placement", destination_id=17), row)["essential"])

    def test_search_case_and_finish_prose_can_vary(self):
        row = row_for("find_objects", dict(text="red block"))
        self.assertTrue(score(xml("find_objects", text=" Red    BLOCK."), row)["essential"])
        self.assertFalse(score(xml("find_objects", text="blue block"), row)["essential"])
        finish = dict(type="function", function=dict(name="finish", parameters=dict(
            required=["status", "summary"], properties={"status": {"type": "string", "enum": ["complete"]},
                                                       "summary": {"type": "string"}})))
        row = row_for("finish", dict(status="complete", summary="Task done."), tools=[finish])
        self.assertEqual(score(xml("finish", status="complete", summary="Stack complete."), row)["outcome"],
                         "equivalent")

    def test_incomplete_extra_and_duplicate_markup(self):
        single = xml("pick_and_place", source_id=12, destination_id=17)
        repeat = single.replace("</function>", "<parameter=source_id>12</parameter></function>")
        for wrong in (single + single, single[:-3], single + "\nextra text", repeat):
            self.assertEqual(score(wrong, self.row)["outcome"], "invalid_protocol")

    def test_paired_changes_compare_only_rows_present_in_both_models(self):
        before = score(xml("pick_and_place", source_id=17, destination_id=12), self.row)
        after = score(xml("pick_and_place", **self.expected), self.row)
        metadata = dict(family="transfer", phase="execute", expected_tool="pick_and_place", episode="scene-1")
        probes = [dict(metadata, choices=dict(base=before, tuned=after)), dict(metadata, choices=dict(base=after))]
        summary = summarize(probes, ("base", "tuned"))
        self.assertEqual(summary["models"]["base"]["overall"]["count"], 2)
        self.assertEqual(summary["models"]["base"]["episode_reference_steps"],
                         dict(count=1, all_steps_essential=0))
        paired = summary["paired"]["base -> tuned"]
        self.assertEqual(paired["count"], 1)
        self.assertEqual(paired["essential"], dict(gained=1, lost=0, net=1))

    def test_rejects_shared_episode_and_rehashed_images(self):
        with tempfile.TemporaryDirectory() as out:
            root = Path(out)
            (root / "images").mkdir()
            row = copy.deepcopy(self.row)
            row["images"] = ["images/heldout.jpg"]
            row["messages"][0]["content"] = [dict(type="image", image=row["images"][0])]
            (root / row["images"][0]).write_bytes(b"RGB fixture")
            val = root / "val.jsonl"
            val.write_text(json.dumps(row) + "\n")
            _, _, hashes = rows_and_hash(val)
            train = root / "train.jsonl"
            train.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "episode"):
                assert_disjoint(train, {"scene-1"}, hashes)
            row["meta"]["episode"] = "another"
            row["images"] = ["images/newname.jpg"]
            (root / row["images"][0]).write_bytes(b"RGB fixture")
            train.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "image"):
                assert_disjoint(train, {"scene-1"}, hashes)


if __name__ == "__main__":
    unittest.main()
