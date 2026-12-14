"""A small gym-style environment around one EpiMem episode.

Robot: Franka FR3 arm + Robotiq 2F-85 gripper on a holonomic base.

Observation (dict):
    instruction   str, the task in words
    nav_rgb       (H, W, 3) uint8   mast camera (robot_0/navigation_cam)
    nav_depth     (H, W) float32    metres, 0 = no return
    wrist_rgb     (H, W, 3) uint8   wrist camera (robot_0/wrist_cam)
    wrist_depth   (H, W) float32
    arm_qpos      (7,)  arm joint angles, rad
    gripper       float  0 = open, 1 = closed
    base_pose     (3,)  x, y (m), yaw (rad) relative to where the robot started (odometry)
    time          float  simulated seconds

Action: 11 numbers, all absolute targets (see ACTION_LAYOUT)
    [0:7]  arm joint angles, rad
    [7]    gripper, 0 = open, 1 = closed
    [8:11] base x, y, yaw in the start frame (same frame as obs['base_pose'])
Targets are reached by the robot's position controllers. Between two actions the target moves linearly from
the previous one to the new one, so keep consecutive actions close (as a real controller would need).
"""
import atexit

import numpy as np
import mujoco

from .scene import load_episode
from .scoring.scorer import CompositeReplayScorer
from pathlib import Path

ACTION_LAYOUT = {'arm': slice(0, 7), 'gripper': 7, 'base': slice(8, 11)}
ARM_JOINTS = [f'robot_0/fr3_joint{i}' for i in range(1, 8)]
BASE_JOINTS = ['robot_0/base_x', 'robot_0/base_y', 'robot_0/base_theta']
GRIPPER_JOINT = 'robot_0/gripper/left_driver_joint'
GRIPPER_CLOSED_QPOS = 0.9           # driver joint angle when fully closed
GRIPPER_CTRL_MAX = 255.0            # actuator command for "closed"
CAMERAS = {'nav': 'robot_0/navigation_cam', 'wrist': 'robot_0/wrist_cam'}
SCORE_EVERY_S = 0.02                # the scorer watches the state at 50 Hz (heating time, opened doors)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class EpiMemEnv:
    def __init__(self, episode, image_size=(480, 640), control_hz=10, depth=True, render=True):
        self.episode = Path(episode)
        self.height, self.width = image_size
        self.control_hz = control_hz
        self.depth, self.render_images = depth, render
        self.model, self.data, self.task = load_episode(self.episode)
        m = self.model
        self.arm_q = [m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS]
        self.base_q = [m.jnt_qposadr[m.joint(n).id] for n in BASE_JOINTS]
        self.grip_q = m.jnt_qposadr[m.joint(GRIPPER_JOINT).id]
        self.substeps = max(1, int(round(1.0 / (control_hz * m.opt.timestep))))
        self.time_limit = float(self.task.get('sim_time_limit_s', 900.0))
        self.renderer = None
        if render:
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.width)
            m.vis.global_.offheight = max(m.vis.global_.offheight, self.height)
            self.renderer = mujoco.Renderer(m, self.height, self.width)
            atexit.register(self.close)       # free the GL context before Python shuts down
            self.scene_option = mujoco.MjvOption()
            self.scene_option.geomgroup[0] = 0       # hide collision proxies, as in the dataset videos
            self.scene_option.sitegroup[:] = 0
        self._initial_state = None
        self.reset()

    # ------------------------------------------------------------------ episode
    def reset(self):
        if self._initial_state is None:
            kind = mujoco.mjtState.mjSTATE_INTEGRATION
            self._initial_state = (np.empty(mujoco.mj_stateSize(self.model, kind)), kind)
            mujoco.mj_getState(self.model, self.data, self._initial_state[0], kind)
        mujoco.mj_setState(self.model, self.data, *self._initial_state)
        mujoco.mj_forward(self.model, self.data)
        self.start = self.data.qpos[self.base_q].copy()
        self.scorer = CompositeReplayScorer(self.model, self.data, self.episode)
        self.initial_snapshot = self.scorer.snapshot(self.data)
        self._last_observe = None
        self.steps = 0
        return self.observe()

    @property
    def done(self):
        return self.data.time >= self.time_limit

    # ------------------------------------------------------------------ frames
    def to_world_base(self, base):
        x0, y0, th0 = self.start
        c, s = np.cos(th0), np.sin(th0)
        return np.array([x0 + c * base[0] - s * base[1], y0 + s * base[0] + c * base[1], th0 + base[2]])

    def base_pose(self):
        x0, y0, th0 = self.start
        x, y, th = self.data.qpos[self.base_q]
        c, s = np.cos(th0), np.sin(th0)
        dx, dy = x - x0, y - y0
        return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(th - th0)])

    def current_action(self):
        """The action that holds the robot where its controllers are aiming now (a good starting point)."""
        ctrl = self.data.ctrl
        a = np.zeros(11)
        a[0:7] = ctrl[0:7]
        a[7] = ctrl[7] / GRIPPER_CTRL_MAX
        x0, y0, th0 = self.start
        c, s = np.cos(th0), np.sin(th0)
        dx, dy = ctrl[8] - x0, ctrl[9] - y0
        a[8:11] = [c * dx + s * dy, -s * dx + c * dy, wrap(ctrl[10] - th0)]
        return a

    def action_to_ctrl(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (11,):
            raise ValueError(f'action must have 11 numbers, got shape {action.shape}')
        m = self.model
        ctrl = np.zeros(m.nu)
        ctrl[0:7] = action[0:7]
        ctrl[7] = np.clip(action[7], 0, 1) * GRIPPER_CTRL_MAX
        world = self.to_world_base(action[8:11])
        # the yaw joint is not wrapped: aim at the equivalent angle nearest the current target
        world[2] = self.data.ctrl[10] + wrap(world[2] - self.data.ctrl[10])
        ctrl[8:11] = world
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        limited = m.actuator_ctrllimited.astype(bool)
        ctrl[limited] = np.clip(ctrl[limited], lo[limited], hi[limited])
        return ctrl

    # ------------------------------------------------------------------ stepping
    def _physics_step(self):
        mujoco.mj_step(self.model, self.data)
        t = float(self.data.time)
        # objects start ~2 mm above their supports: retake the starting snapshot until they settle (as the eval does)
        if t <= 0.5 and any(v.get('support') is None for v in self.initial_snapshot['objects'].values()
                            if v.get('category') != 'basket'):
            self.initial_snapshot = self.scorer.snapshot(self.data)
        if self._last_observe is None or t - self._last_observe >= SCORE_EVERY_S - 1e-8:
            self.scorer.observe(self.data)
            self._last_observe = t

    def step(self, action):
        """Apply one action for 1/control_hz simulated seconds. Returns (obs, done, info)."""
        start, goal = self.data.ctrl.copy(), self.action_to_ctrl(action)
        for i in range(1, self.substeps + 1):
            self.data.ctrl[:] = start + (goal - start) * (i / self.substeps)
            self._physics_step()
            if self.done:
                break
        self.steps += 1
        return self.observe(), self.done, {'time': float(self.data.time)}

    def step_ctrl(self, ctrl):
        """Low level: one physics step (2 ms) with raw actuator commands (model.nu numbers)."""
        self.data.ctrl[:] = ctrl
        self._physics_step()

    # ------------------------------------------------------------------ outputs
    def render(self, camera, depth=False):
        r = self.renderer
        if depth:
            r.enable_depth_rendering()
        r.update_scene(self.data, camera=CAMERAS.get(camera, camera), scene_option=self.scene_option)
        image = r.render().copy()
        if depth:
            r.disable_depth_rendering()
            image = image.astype(np.float32)
        return image

    def observe(self):
        q = self.data.qpos
        obs = dict(instruction=self.task['instruction'], arm_qpos=q[self.arm_q].copy(),
                   gripper=float(np.clip(q[self.grip_q] / GRIPPER_CLOSED_QPOS, 0, 1)),
                   base_pose=self.base_pose(), time=float(self.data.time))
        if self.render_images:
            for cam in CAMERAS:
                obs[f'{cam}_rgb'] = self.render(cam)
                if self.depth:
                    obs[f'{cam}_depth'] = self.render(cam, depth=True)
        return obs

    def score(self):
        """Task result from simulator state. For logging only: never feed it to the policy."""
        checks = self.scorer.score(self.initial_snapshot, self.data)
        progress = self.scorer.progress(self.initial_snapshot, self.data)
        return dict(success=bool(checks) and all(checks.values()), checks=checks,
                    progress=progress['rate'], progress_steps=progress['steps'])

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
