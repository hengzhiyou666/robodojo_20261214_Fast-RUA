from dataclasses import replace
from unittest import TestCase

from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.xpl.grasp_validator import GraspValidator


class GraspValidatorTests(TestCase):
    def setUp(self):
        self.check = GraspValidator(ROBODOJO).misses_edge
        self.obj = Thing(3, "object", True, (.1, -.2, .805), .845, (.14, .14, .08),
                         round=True, views=["head", "right_wrist"], err_mm=3, seq=4, step=10)
        self.pose = rotation_of(90, 45, 0)

    def test_centre_and_reachable_alternatives(self):
        obj = self.obj
        self.assertTrue(self.check(obj, (.105, -.199, .81), self.pose, 20))
        self.assertFalse(self.check(obj, (.16, -.2, .83), self.pose, 20))
        self.assertFalse(self.check(obj, (.1, -.2, .88), self.pose, 20))
        self.assertFalse(self.check(obj, obj.center, rotation_of(0, 45, 0), 20))
        self.assertFalse(self.check(replace(obj, size=(.08, .08, .08)), obj.center, self.pose, 20))

    def test_unknown_or_ambiguous_geometry(self):
        for changed in (dict(views=["head"]), dict(views=["head", "head"]), dict(round=False),
                        dict(warning="occluded"), dict(err_mm=18), dict(step=None), dict(step=80),
                        dict(on="held by left"), dict(err_mm=float("nan")), dict(top=None)):
            with self.subTest(**changed):
                self.assertFalse(self.check(replace(self.obj, **changed), self.obj.center, self.pose, 20))
        self.assertFalse(self.check(self.obj, self.obj.center, self.pose, 36))
        self.assertFalse(self.check(None, self.obj.center, self.pose, 20))
