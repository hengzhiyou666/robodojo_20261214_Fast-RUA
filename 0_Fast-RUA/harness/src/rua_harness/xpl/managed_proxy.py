"""Reusable geometry tools available only on the RGB policy path."""
from ..robot.proxy import Robot as BaseRobot


class Robot(BaseRobot):
    def scan_scene(self, query=None):
        """Move eligible empty hands aside, then search the head image and attach numbered outlines.

        Pass a short noun phrase or omit it to repeat recent searches (initially
        'object'). Returns visible_ids, objects, moved_arms and skipped_arms.
        Check fingers_in_view and measurement warnings before choosing a target.
        Use look() for a picture without any motion.
        """
        return self._call("scan_scene", (query,), {})

    def side_view(self, arm, source):
        """Inspect a free-standing Mask or Thing with an empty wrist from the side.

        Moves the arm and attaches wrist and head RGB views. Returns the viewing
        geometry. Remeasure the Thing after the move before using its coordinates.
        """
        return self._call("side_view", (arm, source), {})

    def rim_pick(self, arm, source, destination=None):
        """Observe and lift an upright, open circular container by its wall.

        source is a current Mask or Thing. Optional destination is a support
        Thing or world xyz of the desired bottom, used to preflight the carry.
        Check status and inspect the views before deciding whether to place.
        """
        return self._call("rim_pick", (arm, source, destination), {})

    def pick_object(self, arm, source, destination=None, *, grasp_mode="auto", lift_height_m=None):
        """Plan and lift a measured tabletop object. Optionally preflight a support.

        Auto uses an exterior pinch or a circular rim. Before using rim or auto
        on a wide object, visually confirm a clear opening and a free wall.
        lift_height_m is an optional positive minimum rise from the grasp in
        metres. Inspect the grip after lifting. Keep holding if requested.
        """
        options = dict(grasp_mode=grasp_mode)
        if lift_height_m is not None:
            options["lift_height_m"] = lift_height_m
        return self._call("pick_object", (arm, source, destination), options)

    def place(self, arm, destination=None):
        """Place the held object at a support Thing or bottom xyz, or use the preflight goal."""
        return self._call("place", (arm, destination), {})

    def pick_and_place(self, arm, source, destination, *, grasp_mode="auto"):
        """Transfer one compact object or an upright container with an open circular rim.

        Pass a support Thing or Mask to remeasure its current top before pickup,
        or xyz for the desired bottom centre. Use pinch for a compact exterior, rim for a free wall.
        Before rim or auto on a wide object, visually confirm a free interior.
        Inspect the attached views. A release does not verify placement.
        """
        return self._call("pick_and_place", (arm, source, destination), dict(grasp_mode=grasp_mode))

    def release_here(self, arm, *, confirm=False):
        """Recovery only. After inspecting a safe support, explicitly open in place."""
        return self._call("release_here", (arm,), dict(confirm=confirm))

    def __repr__(self):
        return ("robot: pick_and_place, rim_pick, place, pick_object, side_view, scan_scene, release_here | "
                "wait, find, measure, to_world, to_pixel, task, state, image, look, camera, things | "
                "goto (dry_run or special motion), gripper (special motion). For home use the recover tool.")
