"""Synthetic point sets through actual relation filters, X5 motion and IK.

No inference or simulator is used. Only the RGB-to-cloud acquisition boundary
is replaced by samples of known surfaces. These tests do not measure policy
success, grip physics, or the placement predictor.
"""
from dataclasses import replace
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rua_harness.geometry import apply, homogeneous, invert, rot_z
from rua_harness.motion import ik
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pinch import plan_pinch
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.motion.rim import Plan
from rua_harness.robot.results import Mask, Thing
from rua_harness.vision.placement_cloud import analyze_cloud
from rua_harness.xpl.placement import Payload, Placement
from rua_harness.xpl.rim_vision import Rim


_TABLE = ROBODOJO.table_z
_BOTTOM = np.array([-.23, -.13, _TABLE])
_BASE = np.array([-.14, -.06, _TABLE])


def _thing(key, bottom, size, **kwargs):
    views = ["head", "left_wrist"]
    masks = {cam: Mask(key * 2 + i, cam, "part", .99, np.ones((8, 8), bool), (0, 0, 7, 7),
                       (3.5, 3.5), 64, seq=3) for i, cam in enumerate(views)}
    center = tuple(bottom + [0., 0., size[2] / 2])
    return Thing(key, "part", True, center, bottom[2] + size[2], size, on_z=bottom[2],
                 seq=3, step=4, views=views, masks=masks, err_mm=.5, **kwargs)


def _block():
    # A filled top and three observed side contours. Its long axis is world Y.
    y, x = np.mgrid[-25:26, -13:14].reshape(2, -1)
    top = np.column_stack((x, y, np.full(len(x), 50)))
    edge = top[(abs(x) == 13) | (abs(y) == 25)]
    sides = [edge * [1, 1, 0] + [0, 0, h] for h in (4, 15, 32)]
    return analyze_cloud(np.vstack([top, *sides]) / 1000 + _BOTTOM, uncertainty_m=.001, table_z=_TABLE)


def _receiver(shape, *, width=24, depth=15):
    # The recess is offset by 4 mm and the entire receiver rotated 30 degrees.
    y, x = np.mgrid[-54:55, -41:42].reshape(2, -1)
    hole = (abs(x) < width) & (abs(y - 4) < 40)
    visible = np.ones(len(x), bool)
    if shape == "round":
        visible = np.hypot(x, y) < 40
        hole = np.hypot(x, y) < 36
    elif shape == "solid":
        hole[:] = False
    elif shape == "partial":
        visible = (abs(x) > 8) | (abs(y) > 8)
    points = np.column_stack((x, y, np.where(hole, 11, 11 + depth)))[visible] / 1000
    points = points @ rot_z(math.radians(30)).T + _BASE
    return analyze_cloud(points, uncertainty_m=.001, table_z=_TABLE)


class TestRelationPlanning(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RUA_ANYPLACE_ENABLED="0", RUA_ANYPLACE_ROOT=""))
        arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in ROBODOJO.arms}
        chains = {a: arm_chain(a, ROBODOJO) for a in arms}
        self.driver = SimpleNamespace(now=SimpleNamespace(arms=arms), chains=chains)
        self.events = []

        def dispatch(name, args, kwargs):
            self.assertEqual(name, "measure", "preflight must not issue any motion")
            return args[0]

        self.host = SimpleNamespace(rig=ROBODOJO, driver=self.driver, snap=SimpleNamespace(seq=3, step=4),
                                    dispatch=dispatch, log=self.events.append)
        source = _thing(2, _BOTTOM, (.05, .026, .05), grip_yaw=0.)
        grasp = homogeneous(rotation_of(90., 0., 0.), _BOTTOM + [0., .005, .031])
        self.payload = Payload(source, _block(), _BOTTOM, grasp)
        self.pre, self.lift = grasp.copy(), grasp.copy()
        self.pre[2, 3] += .065
        self.lift[2, 3] += .09

    def context(self, relation, cloud, orientation="auto"):
        circular = cloud.opening is not None and cloud.opening.round
        size = (.080, .080) if circular else (.108, .082)
        target = _thing(3, _BASE, (*size, cloud.top_z - _TABLE), round=circular)
        with patch("rua_harness.vision.placement_cloud.placement_cloud", return_value=cloud):
            return Placement(self.host, "left", target, relation, orientation)

    def preflight(self, ctx):
        return ctx._preflight(self.payload, pre_world=self.pre, lift_world=self.lift)

    def follow_kinematically(self, poses):
        """Propagate only the synthetic joint state with the production X5 equations."""
        chain = self.driver.chains["left"]
        arm = self.driver.now.arms["left"]
        for pose in poses:
            solution = ik.refine(chain, pose, arm.joints)
            self.assertTrue(solution.reached and solution.clear)
            path, reason = ik.line_path(chain, arm.joints, solution.q, pose)
            self.assertIsNotNone(path, reason)
            arm.joints = path.waypoints[-1].copy()
        return chain.grasp_pose(arm.joints)

    def test_slot_real_ik_from_pick_through_turn_feed_and_open_retreat(self):
        cloud = _receiver("slot")
        ctx = self.context("slot", cloud)
        start = self.driver.now.arms["left"].joints.copy()
        before = self.preflight(ctx)
        self.assertIsNotNone(before)
        self.assertEqual(ctx.selected.origin, "geometry")
        np.testing.assert_array_equal(start, self.driver.now.arms["left"].joints)
        self.follow_kinematically([self.pre, self.payload.grasp, self.lift])
        plan = ctx.loaded_plan(self.payload)
        self.assertAlmostEqual(plan.loaded[-1].angles[1], 30., delta=.2)
        tcp = self.follow_kinematically([w.pose for w in plan.loaded])
        # Recover the actual object bottom, compensating the eccentric grip.
        bottom = apply(tcp @ invert(self.payload.grasp), _BOTTOM[None, :])[0]
        op = cloud.opening
        np.testing.assert_allclose(bottom[:2], op.center_xy, atol=ik.POS_TOL)
        self.assertGreater(np.linalg.norm(bottom[:2] - _BASE[:2]), .003)
        self.assertAlmostEqual(bottom[2], op.floor_z + ctx.margin, delta=ik.POS_TOL)
        self.assertLess(bottom[2], cloud.top_z)
        self.assertLessEqual(cloud.top_z - bottom[2], op.max_descent_m)
        withdrawn = self.follow_kinematically([w.pose for w in plan.retreat])
        self.assertGreater(withdrawn[2, 3], tcp[2, 3] + .04)

    def test_grip_rejected_for_finger_interference_then_real_pinch_selects_feasible_pair(self):
        ctx = self.context("slot", _receiver("slot"))
        payload = self.payload
        accept = ctx.pair(payload.source)
        shape = Rim(*_BOTTOM[:2], .025, _TABLE + .05)
        low = Plan(tuple(self.pre[:3, 3]), (*_BOTTOM[:2], _TABLE + .020), tuple(self.lift[:3, 3]),
                   (90., 0., 0.))
        self.assertFalse(accept(low, payload.cloud, shape, None))
        self.assertIsNone(ctx.selected)
        self.assertIn("hand_obstacle", self.events[-1]["rejected"])
        path = plan_pinch(self.host, "left", payload.source, None,
                          accept_path=lambda path: accept(path, payload.cloud, shape, None))
        self.assertGreater(path.grasp[2], low.grasp[2])
        self.assertIsNotNone(ctx.selected)
        self.assertFalse(accept(low, payload.cloud, shape, None))
        self.assertIsNone(ctx.selected, "failed preflight must invalidate a previous choice")

    def test_transit_obstacle_survives_excluding_source_and_bare_table(self):
        background = np.array([_BOTTOM + [0., 0., .025], _BASE])
        clear = replace(_receiver("slot"), background_m=background)
        self.assertIsNotNone(self.preflight(self.context("slot", clear)))
        barrier = [-.18, -.09, _TABLE + .101]
        obstructed = replace(clear, background_m=np.vstack([background, barrier]))
        ctx = self.context("slot", obstructed)
        self.assertIsNone(self.preflight(ctx))
        self.assertIn("hand_obstacle", self.events[-1]["rejected"])

    def test_aligned_rotates_grip_offset_with_the_object(self):
        ctx = self.context("aligned", _receiver("solid"))
        plan = self.preflight(ctx)
        self.assertIsNotNone(plan)
        tcp = plan.loaded[-1]
        self.assertAlmostEqual(tcp.angles[1], 30., delta=.1)
        offset = rot_z(math.radians(30)) @ [0., .005, .031]
        np.testing.assert_allclose(tcp.point, np.asarray(ctx.goal) + offset + [0., 0., ctx.margin], atol=1e-5)

    def test_inside_round_recess_preserves_yaw_and_releases_below_lip(self):
        cloud = _receiver("round")
        ctx = self.context("inside", cloud)
        plan = self.preflight(ctx)
        self.assertIsNotNone(plan)
        end = plan.loaded[-1]
        self.assertAlmostEqual(end.angles[1], 0.)
        self.assertLess(end.point[2] - .031, cloud.top_z)
        self.assertAlmostEqual(end.point[2] - .031, cloud.opening.floor_z + ctx.margin)

    def test_no_slot_from_missing_floor_or_flat_surface(self):
        for shape in ("partial", "solid"):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "opening|floor"):
                self.context("slot", _receiver(shape))

    def test_visible_floor_does_not_overrule_shallow_recess_clearance(self):
        cloud = _receiver("slot", depth=7)
        self.assertIsNotNone(cloud.opening.floor_z)
        ctx = self.context("slot", cloud)
        self.assertIsNone(self.preflight(ctx))
        self.assertIsNone(ctx.selected)

    def test_alignment_needs_observed_axes(self):
        uncertain = replace(self.payload, cloud=replace(self.payload.cloud, yaw_deg=None))
        cases = [("aligned", _receiver("solid"), "auto", uncertain),
                 ("slot", _receiver("slot", width=37), "auto", uncertain),
                 ("slot", _receiver("slot", width=37), "preserve", uncertain),
                 ("inside", _receiver("round"), "align", self.payload)]
        for relation, cloud, orientation, payload in cases:
            with self.subTest(relation=relation, orientation=orientation), self.assertRaises(ValueError):
                self.context(relation, cloud, orientation)._options(payload)

    def test_off_axis_or_narrow_slot_is_not_a_top_placement(self):
        for cloud, orientation in [(_receiver("slot"), "preserve"), (_receiver("slot", width=15), "auto")]:
            with self.subTest(orientation=orientation), self.assertRaises(ValueError):
                self.context("slot", cloud, orientation)._options(self.payload)

    def test_missing_table_evidence_cannot_authorize_beside(self):
        ctx = self.context("beside", _receiver("solid"))
        with self.assertRaises(ValueError):
            ctx._options(self.payload)

    def test_beside_discards_infeasible_seats_until_a_reachable_one(self):
        y, x = np.mgrid[-140:141:3, -140:141:3].reshape(2, -1)
        table = np.column_stack((x, y, np.zeros(len(x)))) / 1000 + _BASE
        visible = ((np.linalg.norm(table - _BASE, axis=1) > .07)
                   & (np.linalg.norm(table - _BOTTOM, axis=1) > .03))
        ctx = self.context("beside", replace(_receiver("solid"), background_m=table[visible]))
        plan = self.preflight(ctx)
        self.assertIsNotNone(plan)
        attempts = [e for e in self.events if e["kind"] == "placement_preflight"]
        self.assertGreater(len(attempts), 1)
        self.assertTrue(all(not e["feasible"] and e["rejected"] for e in attempts[:-1]))
        self.assertTrue(attempts[-1]["feasible"])
        seat = apply(ctx.selected.transform, _BOTTOM[None, :])[0]
        self.assertLess(seat[1], _BASE[1])
        self.assertAlmostEqual(seat[2], _TABLE)

    def test_slot_checks_an_analytic_displacement_before_trusting_its_seat(self):
        ctx = self.context("slot", _receiver("slot"))
        goal = ctx._options(self.payload)[0].transform
        translated = goal.copy()
        translated[2, 3] += .001
        corrected = ctx._proposal(self.payload, translated)
        np.testing.assert_allclose(corrected.transform, goal)
        self.assertTrue(ctx._safe(self.payload, corrected))
        translated[2, 3] += .005
        with self.assertRaises(ValueError):
            ctx._proposal(self.payload, translated)
        outside = goal.copy()
        outside[0, 3] += .035
        self.assertFalse(ctx._safe(self.payload, ctx._proposal(self.payload, outside)))

    def test_missing_optional_predictor_keeps_a_verified_geometry_candidate(self):
        with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="1"):
            ctx = self.context("slot", _receiver("slot"))
            self.assertIsNotNone(self.preflight(ctx))
            self.assertEqual(ctx.selected.origin, "geometry")
            self.assertTrue(any(e.get("status") == "unavailable" for e in self.events))

    def test_hang_requires_a_predictor_and_positive_loop_and_shaft_evidence(self):
        cloud = _receiver("solid")
        with self.assertRaises(ValueError):
            self.context("hang", cloud)
        # No assets, no inference. Even a rigid transform aimed at the
        # receiving surface cannot thread a solid block onto a flat plate.
        with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="1"):
            ctx = self.context("hang", cloud)
            with self.assertRaises(ValueError):
                ctx._proposal(self.payload, homogeneous(np.eye(3), np.asarray(ctx.goal) - _BOTTOM))
            with self.assertRaises(ValueError):
                ctx._options(self.payload)

    def test_outdated_observation_stops_before_planning(self):
        self.host.snap.step += 1
        with self.assertRaisesRegex(ValueError, "current"):
            self.context("inside", _receiver("round"))
