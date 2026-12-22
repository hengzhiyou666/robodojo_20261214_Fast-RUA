"""Synthetic RGB measurements only. No placement command is an observation."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.robot.results import Mask, Thing
from rua_harness.xpl.object_tools import ObjectTools
from rua_harness.xpl.verify_relation import verify_relation


def item(key, xy, z, size, on="table", yaw=0.):
    masks = {}
    for cam in ("head", "left_wrist"):
        pixels = np.zeros((12, 12), bool)
        y = 1 if key == 4 else 7
        pixels[y:y+4, 3:9] = True
        masks[cam] = Mask(key, cam, "part", .95, pixels, (3, y, 8, y+3), (5., y+2.), 24, seq=17)
    return Thing(key, "part", True, (*xy, z + size[2]/2), z + size[2], size,
                 grip_yaw=yaw + 90, on=on, on_z=z, views=list(masks), err_mm=1.,
                 masks=masks, seq=17, step=90)


class RelationTests(TestCase):
    def setUp(self):
        self.support = item(9, (.12, .08), .75, (.16, .10, .05))
        self.source = item(4, (.12, .08), .80, (.06, .03, .04), "Thing#9")
        self.release = dict(source=4, target=9, seq=15, xy=(.12, .08), relation="on")
        self.manager = NS(last_release=self.release, carries={})
        self.host = NS(snap=NS(seq=17, step=90), rig=NS(table_z=.75), scene=NS(records={}),
                       _things=lambda: [self.source, self.support])
        self.dispatch = Mock(return_value=self.support)
        self.api = ObjectTools(NS(host=self.host, manipulation=self.manager, dispatch=self.dispatch))

    def check(self, relation=None, key=None):
        return verify_relation(self.api, self.support, relation=relation, source_id=key)["relation_verified"]

    def test_result_uses_measured_relation_and_no_added_motion(self):
        result = json.loads(self.api.call("verify_placement", {"destination_id": 9}))
        self.assertIs(result["relation_verified"], True)
        self.assertEqual((result["source"], result["target"], result["relation"]), (4, 9, "on"))
        self.assertNotIn("success", result)
        self.assertEqual([call.args[0] for call in self.dispatch.call_args_list], ["look", "measure"])
        self.release["xy"] = (-.5, .4)  # a command cannot override the fresh measurements
        self.assertIs(self.check(), True)
        self.source = replace(self.source, center_xyz=(-.25, .08, .82))
        self.assertIs(self.check(), False)

    def test_target_binding_and_explicit_new_id(self):
        self.release["target"] = 21
        result = verify_relation(self.api, self.support)
        self.assertIsNone(result["source"])
        self.assertIsNone(result["relation_verified"])
        self.release["target"] = 9
        self.api.review.ambiguous.add(4)
        self.source = replace(self.source, id=19)
        self.assertIsNone(self.check())
        self.assertIs(self.check(key=19), True)
        self.assertIsNone(self.check(key=9))
        self.dispatch.assert_not_called()

    def test_stale_uncertain_or_merged_is_unknown(self):
        valid = self.source
        for change in (dict(seq=15), dict(step=89), dict(on="table"), dict(on_z=.765),
                       dict(err_mm=float("nan")), dict(warning="partial"), dict(on="held by left"),
                       dict(views=["head"]), dict(masks={}), dict(masks=self.support.masks),
                       dict(top=None), dict(found=False)):
            with self.subTest(fields=list(change)):
                self.source = replace(valid, **change)
                self.assertIsNone(self.check())
        self.source = valid
        self.source.masks["head"].seq = 16
        self.assertIsNone(self.check())
        self.dispatch.assert_not_called()

    def test_pre_release_or_carried_solid_is_never_evidence(self):
        self.release["seq"] = 17
        self.assertIsNone(self.check())
        self.release["seq"] = 16
        self.host.snap.pictures_behind = 1
        self.assertIsNone(self.check())
        self.host.snap.pictures_behind = 0
        self.host.scene.records[4] = NS(set_down=True)
        self.assertIsNone(self.check())
        self.host.scene.records.clear()
        self.host.scene.carried = {"left": {4: np.eye(4)}}
        self.assertIsNone(self.check())
        self.host.scene.carried.clear()
        self.manager.carries["right"] = NS(source=4)
        self.assertIsNone(self.check())
        self.dispatch.assert_not_called()

    def test_axis_modulo_180_and_ambiguous_axis(self):
        self.source.grip_yaw = -89.
        self.assertIs(self.check("aligned"), True)
        self.source.grip_yaw = 1.
        self.assertIs(self.check("aligned"), False)
        self.source.round = True
        self.assertIsNone(self.check("aligned"))

    def test_beside_requires_separate_adjacent_table_footprints(self):
        self.assertIsNone(self.check("beside"))
        self.source = item(4, (.25, .08), .75, (.06, .03, .04))
        self.assertIs(self.check("beside"), True)
        self.source.center_xyz = (.50, .08, .77)
        self.assertIs(self.check("beside"), False)

    def test_hanging_requires_evidence_of_engagement(self):
        self.assertIsNone(self.check("hang"))
        self.source = item(4, (.19, .08), .75, (.06, .03, .04))
        self.assertIs(self.check("hang"), False)

    def test_observed_closed_loop_around_peg_versus_open_arc(self):
        self.host.scene.mask_and_view = Mock()
        self.source = item(4, (.024, 0.), .821, (.038, .006, .038), "something at z 0.821", yaw=90.)
        self.support = item(9, (.04, 0.), .75, (.08, .014, .12))
        # Simulate two *already placed* world clouds. No release pose is provided.
        angle = np.arange(96) * np.pi / 48
        x, a = np.meshgrid(np.linspace(0, .08, 45), angle[::4])
        peg = np.column_stack((x.ravel(), .005 * np.cos(a.ravel()), .84 + .005 * np.sin(a.ravel())))
        y, z = np.meshgrid(np.linspace(-.007, .007, 9), np.linspace(.75, .87, 61))
        post = np.column_stack((np.full(y.size, .08), y.ravel(), z.ravel()))
        ring = np.column_stack((np.full(96, .024), .016 * np.cos(angle), .84 + .016 * np.sin(angle)))
        rack = NS(xyz_m=np.vstack([peg, post]), uncertainty_m=.001)
        loop = NS(xyz_m=ring, uncertainty_m=.001)
        with patch("rua_harness.vision.placement_cloud.placement_cloud", side_effect=[loop, rack, loop, rack]):
            self.assertIs(self.check("hang"), True)
            loop.xyz_m = ring[:64]
            self.assertIsNone(self.check("hang"))

    def aperture(self):
        self.source = item(4, (.12, .08), .765, (.06, .03, .04), "something at z 0.765")
        opening = dict(center_xy=(.12, .08), size_xy=(.10, .06), yaw_deg=0., round=False, floor_z=.765)
        self.release.update(relation="slot", opening=opening, uncertainty_m=.001, yaw_deg=0.,
                            support_top=.80, support_xy=(.12, .08))

    def test_remeasured_support_and_seating_required(self):
        self.aperture()
        self.assertIs(self.check(), True)
        self.assertIs(self.check("inside"), True)
        self.support.center_xyz = (.15, .08, .775)
        self.assertIsNone(self.check())
        self.support.center_xyz = (.12, .08, .775)
        self.support.grip_yaw = 0.
        self.assertIsNone(self.check())
        self.support.grip_yaw = 90.
        self.source.grip_yaw = 0.
        self.assertIsNone(self.check())
        self.source.grip_yaw = 90.
        self.release["opening"]["floor_z"] = None
        self.assertIsNone(self.check())

    def test_an_intended_slot_and_matching_xy_do_not_prove_insertion(self):
        self.assertIsNone(self.check("inside"))
        on_top = self.source
        self.aperture()
        self.source = on_top
        self.assertIsNone(self.check())

    def test_cannot_register_an_off_center_opening_from_an_undirected_axis(self):
        self.aperture()
        self.release["opening"]["center_xy"] = (.13, .08)
        self.source.center_xyz = (.13, .08, .785)
        self.assertIsNone(self.check())

    def test_frame_change_during_verification_discards_all_evidence(self):
        def changing_frame(*args):
            self.host.snap.seq += 1
            return True, "old frame"

        with patch("rua_harness.xpl.verify_relation._check", side_effect=changing_frame):
            self.assertIsNone(self.check())

    def test_current_opening_when_no_saved_aperture(self):
        from rua_harness.vision.placement_cloud import Opening

        self.aperture()
        self.release.pop("opening")
        self.host.scene.mask_and_view = Mock()
        opening = Opening((.12, .08), (.09, .09), 0., .765, .025, True)
        cloud = NS(opening=opening, uncertainty_m=.002)
        with patch("rua_harness.vision.placement_cloud.placement_cloud", return_value=cloud) as read:
            self.assertIs(self.check("inside"), True)
            read.assert_called_once_with(self.host, self.support)
            read.side_effect = ValueError("not visible")
            self.assertIsNone(self.check("inside"))
