"""Conservative preflight for manual top-down closes using public RGB estimates."""

from math import cos, dist, hypot, isfinite, radians

from ..motion.grasp_geometry import PAD_BACK_M
from ..motion.rig import Rig
from ..robot.results import Thing


class GraspValidator:
    """Check for an unreachable outer edge, without inferring an empty cavity.

    The measured outline is an envelope, not a depth map. Only reject a
    centred, nearly vertical pinch on a well observed wide round object.
    Angled and off-centre grasps remain available to the manual fallback.
    """

    def __init__(self, rig: Rig):
        self.rig = rig

    def misses_edge(self, obj: Thing | None, xyz, rotation, step: int | None) -> bool:
        if (obj is None or not obj.found or not obj.round or obj.warning or obj.on.startswith("held")
                or obj.center_xyz is None or obj.size is None or obj.top is None
                or obj.err_mm is None or not 0 <= obj.err_mm <= 8 or len(set(obj.views)) < 2
                or not all(map(isfinite, (*obj.center_xyz, *obj.size, obj.top))) or min(obj.size) <= 0):
            return False
        # Retain a measurement through the short approach that occludes the
        # object, but never infer geometry from an old scene.
        if step is None or obj.step is None or not 0 <= (step - obj.step) * self.rig.step_s <= 1.0:
            return False
        if -rotation[2, 0] < cos(radians(15)):
            return False
        error = obj.err_mm * .001
        if not obj.top - obj.size[2] + error < xyz[2] < obj.top - error:
            return False
        radius = min(obj.size[:2]) / 2
        offset = dist(xyz[:2], obj.center_xyz[:2])
        # Even fully opened, both fingers lie inside the estimated outline.
        # Include the backs, tilt of the tips, and uncertainty on both edges.
        tilt = (self.rig.tip_reach - self.rig.grasp_reach) * hypot(*rotation[:2, 0])
        reach = self.rig.gripper.open_gap_m / 2 + PAD_BACK_M + tilt
        return offset < radius / 3 and offset + reach + 2 * error < radius
