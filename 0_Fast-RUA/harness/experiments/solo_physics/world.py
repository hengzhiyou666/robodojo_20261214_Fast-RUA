"""Independent tabletop MuJoCo contact rig. SI units, right-handed world.

The input is a prescribed X5 TCP trajectory. Only the palm trajectory is
prescribed. Both jaw slides and the free payload are integrated by MuJoCo.
There is no payload constraint, carry transform, grasp detector or attachment.
No robot arm links, sensor delay, contact sensing or joint servo model.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np


TABLE = .765
OPEN = .0887
DT = .001


def _vec(numbers):
    return " ".join(f"{float(x):.10g}" for x in numbers)


def _quat(pose):
    pose = np.asarray(pose, float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < .9999):
        raise ValueError("Expected a rigid 4x4 TCP or camera pose")
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(pose[:3, :3]).ravel())
    return q


def _observer(source, target):
    focus = np.array([*((source + target) / 2), TABLE + .06])
    eye = np.array([.21, -.51, .31]) * max(.92, np.linalg.norm(source - target) / .30)
    back = eye / np.linalg.norm(eye)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    return _vec(focus + eye), _vec([*right, *np.cross(back, right)])


def _finger(sign, friction):
    # Slide coordinate equals the inner pad distance to the mid-plane. X
    # dimensions reproduce the X5 working face, using a rectangular pad
    # in place of the taper. The finger backing is 4 mm behind the face.
    return f"""
    <body name="jaw{sign}">
      <joint name="slide{sign}" type="slide" axis="0 {sign} 0"
             range="0 {OPEN / 2}" damping="2" armature=".004"/>
      <inertial pos="-.024 {sign*.008} 0" mass=".065" diaginertia=".00003 .00005 .00005"/>
      <geom name="pad{sign}" type="box" pos=".00507 {sign*.002} -.00144"
            size=".0075 .002 .00916" material="rubber" friction="{friction} .0015 .0001"/>
      <geom type="box" size=".021 .0035 .009" pos="-.016 {sign*.0075} -.00144" material="alloy"/>
      <geom type="box" size=".012 .007 .013" pos="-.044 {sign*.009} 0" material="steel"/>
      <geom type="box" size=".004 .002 .012" pos="-.045 {sign*.016} 0" material="accent"/>
    </body>"""


def _model(source, dims, yaw, target, base, target_yaw, mass, friction, shape):
    if shape == "cylinder" and not np.isclose(dims[0], dims[1]):
        raise ValueError("Cylinder uses equal X and Y diameters")
    size = dims / 2 if shape == "box" else dims[[0, 2]] / 2
    pos, axes = _observer(source, target)
    return mj.MjModel.from_xml_string(f"""
    <mujoco model="independent_contact">
      <compiler angle="degree"/>
      <option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="40"
              gravity="0 0 -9.81" iterations="60" tolerance="1e-10"/>
      <visual>
        <global offwidth="960" offheight="540"/>
        <quality shadowsize="2048" offsamples="4"/>
        <headlight ambient=".38 .38 .39" diffuse=".34 .34 .34" specular=".15 .15 .15"/>
        <map znear=".003" zfar="8"/>
      </visual>
      <default>
        <geom solref=".004 1" solimp=".94 .99 .0006" condim="4" friction=".55 .001 .0001"/>
      </default>
      <asset>
        <texture name="grid" type="2d" builtin="checker" width="512" height="512"
                 rgb1=".73 .62 .48" rgb2=".78 .67 .52"/>
        <texture name="sky" type="skybox" builtin="gradient" width="256" height="512"
                 rgb1=".14 .24 .30" rgb2=".055 .092 .16"/>
        <material name="surface" texture="grid" texuniform="true" texrepeat="5 5" specular=".05"/>
        <material name="alloy" rgba=".66 .72 .76 1" specular=".6"/>
        <material name="steel" rgba=".14 .20 .26 1" specular=".5"/>
        <material name="accent" rgba=".09 .76 .77 1"/>
        <material name="rubber" rgba=".025 .034 .057 1" specular=".05"/>
        <material name="orange" rgba=".94 .32 .06 1" specular=".13" shininess=".2"/>
        <material name="teal" rgba=".022 .48 .59 1" specular=".12" shininess=".3"/>
      </asset>
      <worldbody>
        <camera name="observer" fovy="34" pos="{pos}" xyaxes="{axes}"/>
        <camera name="sensor" fovy="60" pos="0 0 2"/>
        <light pos="0 -.4 2" dir="-.35 .28 -1" diffuse=".57 .54 .48" specular=".18 .18 .18"
               type="directional" castshadow="true"/>
        <geom name="table" type="box" pos="0 -.05 {TABLE-.025}" size=".70 .55 .025" material="surface"/>
        <geom name="target" type="box" material="teal" size="{_vec(base/2)}"
              pos="{_vec([*target, TABLE+base[2]/2])}" euler="0 0 {target_yaw}"/>
        <body name="source" pos="{_vec([*source, TABLE+dims[2]/2+.0002])}" euler="0 0 {yaw}">
          <freejoint name="payload"/>
          <geom name="object" type="{shape}" size="{_vec(size)}" mass="{mass}" material="orange"
                friction="{friction} .0015 .0001"/>
        </body>
        <!-- The prescribed wrist supports its own mass. Payload and jaws
             remain subject to normal gravity, inertia and friction. -->
        <body name="palm" pos="0 -1.1 1.7" gravcomp="1">
          <freejoint name="tcp"/>
          <inertial pos="-.07 0 0" mass="8" diaginertia=".08 .08 .08"/>
          <geom type="box" pos="-.066 0 0" size=".019 .063 .026" material="steel"/>
          <geom type="box" pos="-.085 0 0" size=".004 .060 .024" material="alloy"/>
          <geom type="cylinder" pos="-.103 0 0" euler="0 90 0" size=".033 .018" material="steel"/>
          <geom type="cylinder" pos="-.116 0 0" euler="0 90 0" size=".034 .003" material="accent"/>
          <geom type="cylinder" pos="-.132 0 0" euler="0 90 0" size=".029 .013" material="alloy"/>
          {_finger(-1, friction)}
          {_finger(1, friction)}
        </body>
      </worldbody>
      <actuator>
        <position joint="slide-1" kp="1800" kv="18" forcerange="-16 16"/>
        <position joint="slide1" kp="1800" kv="18" forcerange="-16 16"/>
      </actuator>
    </mujoco>""")


class World:
    """One free body, a static pedestal and an actuated parallel-jaw gripper."""

    fps = 24

    def __init__(self, source_xy, size_xyz, yaw_deg, target_xy, target_size_xyz,
                 *, target_yaw=0., mass=.075, friction=1., record=False, shape="box"):
        source, dims, target, base = (np.asarray(v, float) for v in
                                      (source_xy, size_xyz, target_xy, target_size_xyz))
        if (source.shape != (2,) or target.shape != (2,) or dims.shape != (3,) or base.shape != (3,)
                or not np.isfinite([*source, *target, *dims, *base, yaw_deg, target_yaw, mass, friction]).all()
                or min(*dims, *base, mass) <= 0 or friction < 0 or shape not in ("box", "cylinder")):
            raise ValueError("Invalid physical fixture")
        self.model = _model(source, dims, yaw_deg, target, base, target_yaw, mass, friction, shape)
        self.data = mj.MjData(self.model)
        self._tcp = self.data.joint("tcp")
        self._slides = [self.data.joint(f"slide{i}") for i in (-1, 1)]
        for joint in self._slides:
            joint.qpos[:] = OPEN / 2
        self.data.ctrl[:] = OPEN / 2
        self._position = self._tcp.qpos[:3].copy()
        self._quaternion = self._tcp.qpos[3:].copy()
        self._started = False
        self._renderers = {}
        self._next = 0.
        self.frames = []
        self.record = False
        self.wait(.1)
        self.record = record
        # Sample video at frame centres. Waiting exactly one second
        # therefore records 24 frames even across several calls.
        self._next = self.data.time + .5 / self.fps

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()

    def _render(self, name, width, height):
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mj.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=name)
        return renderer.render().copy()

    def observe(self, camera):
        """RGB only. Input pinhole uses camera-to-world with local -Z forward, +Y up."""
        w, h = camera.width, camera.height
        if (not np.isclose(camera.fx, camera.fy) or camera.fy <= 0
                or not np.isclose(camera.cx, (w-1)/2) or not np.isclose(camera.cy, (h-1)/2)):
            raise ValueError("This renderer requires a centred square-pixel camera")
        cam = self.model.cam("sensor")
        cam.pos[:] = camera.pose[:3, 3]
        cam.quat[:] = _quat(camera.pose)
        cam.fovy[:] = np.degrees(2 * np.arctan(h / (2 * camera.fy)))
        mj.mj_forward(self.model, self.data)
        return self._render("sensor", w, h)

    def observer(self):
        return self._render("observer", 960, 540)

    @property
    def source_pose(self):
        """For the independent scorer only. Never used to move the hand."""
        b = self.data.body("source")
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = b.xmat.reshape(3, 3), b.xpos
        return t

    @property
    def gap_m(self):
        return float(sum(joint.qpos[0] for joint in self._slides))

    @property
    def contacts(self):
        """Current bodies touching the payload, for scoring only."""
        obj = self.model.geom("object").id
        return [self.model.geom(int(c.geom[1] if c.geom[0] == obj else c.geom[0])).name
                for c in self.data.contact if obj in c.geom]

    def _step(self, next_pos, next_q):
        # Prescribe only the 6-DoF palm. Pass the velocity as well as the
        # pose, so contact friction transfers lateral and upward motion.
        s = self._tcp
        s.qpos[:3], s.qpos[3:] = self._position, self._quaternion
        s.qvel[:3] = (next_pos - self._position) / DT
        mj.mju_subQuat(s.qvel[3:], next_q, self._quaternion)
        s.qvel[3:] /= DT
        mj.mj_step(self.model, self.data)
        self._position, self._quaternion = next_pos, next_q
        if self.record and self.data.time >= self._next:
            self.frames.append(self.observer())
            self._next += 1 / self.fps

    def _sweep(self, seconds, pose=None, opening=None):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Positive duration required")
        n = max(1, round(seconds / DT))
        start, end = self._position, self._position
        q0, q1 = self._quaternion, self._quaternion
        if pose is not None:
            q1 = _quat(pose)
            end = np.asarray(pose, float)[:3, 3].copy()
            if not self._started:
                # First call establishes the initial free-space pose.
                self._position, self._quaternion = start, q0 = end, q1
                self._started = True
        if q0 @ q1 < 0:
            q1 = -q1
        old = self.data.ctrl.copy()
        for i in range(1, n+1):
            f = i/n
            f = f*f*(3 - 2*f)
            q = q0 + f*(q1 - q0)
            if opening is not None:
                self.data.ctrl[:] = old + f*(opening/2 - old)
            self._step(start + f*(end - start), q / np.linalg.norm(q))
        self._tcp.qpos[:3], self._tcp.qpos[3:] = self._position, self._quaternion
        self._tcp.qvel[:] = 0.
        mj.mj_forward(self.model, self.data)

    def move(self, grasp_pose, duration_s):
        self._sweep(duration_s, pose=grasp_pose)

    def grip(self, close, duration_s):
        self._sweep(duration_s, opening=0. if close else OPEN)

    def wait(self, seconds):
        self._sweep(seconds)
