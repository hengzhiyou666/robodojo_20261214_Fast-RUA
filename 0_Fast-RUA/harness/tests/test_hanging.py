"""Synthetic cantilevers and payloads. No simulator, inference model or task data."""
import unittest

import numpy as np

from rua_harness.geometry import apply, homogeneous, invert, rot_y, rot_z
from rua_harness.motion.hanging import INSERTION_M, hanging_approach


def peg(length=.08, radius=.005):
    t, a = np.meshgrid(np.linspace(0, length, 45), np.arange(24) * np.pi / 12)
    return np.array([t, radius * np.cos(a), radius * np.sin(a)]).reshape(3, -1).T


def post(x):
    y, z = np.meshgrid(np.linspace(-.007, .007, 9), np.linspace(-.09, .03, 61))
    return np.array([np.full_like(y, x), y, z]).reshape(3, -1).T


def loop(x=.024, radius=.016):
    a, b = np.meshgrid(np.arange(96) * np.pi / 48, np.arange(16) * np.pi / 8)
    r = radius + .003 * np.cos(b)
    return np.array([x + .003 * np.sin(b), r * np.cos(a), r * np.sin(a)]).reshape(3, -1).T


class TestHangingApproach(unittest.TestCase):
    def setUp(self):
        self.source = loop()
        self.target = np.vstack([peg(), post(.08)])

    def check(self, source=None, target=None, delta=None, error=.001):
        return hanging_approach(self.source if source is None else source,
                                self.target if target is None else target,
                                np.eye(4) if delta is None else delta, uncertainty_m=error)

    def test_supported_peg_resolves_both_signs(self):
        np.testing.assert_allclose(self.check(), [1., 0., 0.], atol=.04)
        opposite = np.vstack([peg(), post(0.)])
        np.testing.assert_allclose(self.check(loop(.056), opposite), [-1., 0., 0.], atol=.04)

    def test_rotation_and_another_branch_do_not_force_a_rack_center(self):
        rack = np.vstack([self.target, self.target @ rot_z(.7) + [0., .09, .11]])
        for angle in np.arange(12) * np.pi / 6:
            with self.subTest(angle=angle):
                turn = rot_z(angle)
                np.testing.assert_allclose(self.check(self.source @ turn, rack @ turn), turn[0], atol=.04)

    def test_displaced_rotated_placement_and_noisy_cloud(self):
        rng = np.random.default_rng(27)
        world = homogeneous(rot_z(2.34) @ rot_y(.08), (.17, -.22, .91))
        delta = homogeneous(rot_z(-.72), (.34, .15, -.08))
        observed = apply(invert(delta), apply(world, self.source))
        rack = apply(world, self.target)
        a = observed + rng.normal(0., .00015, observed.shape)
        b = rack + rng.normal(0., .00015, rack.shape)
        direction = self.check(a, b, delta)
        self.assertAlmostEqual(np.linalg.norm(direction), 1.)
        np.testing.assert_allclose(direction, world[:3, 0], atol=.04)
        with self.assertRaises(ValueError):
            self.check(a, b, invert(delta))

    def test_bare_rod_two_roots_vertical_post_and_disconnected_support(self):
        for rack in (peg(), np.vstack([self.target, post(0.)]), post(.023),
                     np.vstack([peg(), post(.09)]), self.target @ rot_y(1.4),
                     self.target[np.abs(self.target[:, 0] - .021) > .006]):
            with self.subTest(), self.assertRaises(ValueError):
                self.check(target=rack)

    def test_open_or_wrongly_aligned_loop_and_partial_overlap(self):
        for part in (self.source[self.source[:, 1] > -.01], self.source + [0, .04, 0],
                     self.source + [0., .008, 0.], self.source @ rot_z(np.pi / 2),
                     loop(radius=.011), loop(x=.001), loop(x=INSERTION_M + .01)):
            with self.subTest(), self.assertRaises(ValueError):
                self.check(source=part)

    def test_filled_hole_and_target_obstacle_partway_through_feed(self):
        with self.assertRaises(ValueError):
            self.check(source=np.vstack([self.source, [.024, 0., 0.]]))
        # No contact at either endpoint, but the extra observed point blocks
        # the upper edge of the ring halfway along the straight approach.
        with self.assertRaises(ValueError):
            self.check(target=np.vstack([self.target, [.001, 0., .016]]))

    def test_invalid_inputs_and_underresolved_measurement(self):
        for error in (-.1, np.nan, np.inf, None, True, .007, .005):
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.check(error=error)
        for arg in [dict(source=np.ones((12, 3))), dict(source=np.zeros((64, 4))),
                    dict(source=np.full((100, 3), np.nan)), dict(target=self.target * 1000),
                    dict(delta=np.eye(3)), dict(delta=np.diag((-1, 1, 1, 1))),
                    dict(delta=np.full((4, 4), np.inf))]:
            with self.subTest(), self.assertRaises(ValueError):
                self.check(**arg)
