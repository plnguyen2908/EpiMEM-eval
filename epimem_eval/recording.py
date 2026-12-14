"""Read an episode's recording (episode/recording/, from `download.py --videos` / `--actions`).

Videos (download --videos):
    nav_rgb.mp4, wrist_rgb.mp4      640x480, 25 fps; frame i shows simulated time i/25 s
    nav_depth.mkv, wrist_depth.mkv  640x480, 5 fps, lossless uint16 millimetres (0 = no return); frame j = time j/5 s
    streams.json                    how the videos were rendered
Actions (download --actions):
    actions.npz         time (N,), ctrl (N, 11) actuator commands before every 2 ms physics step,
                        forcerange (N, 11, 2) actuator force limits in force at that step, stage (N,) index into
                        actions_metadata.json['stages'], qpos (N, 60) state of the recorded model (its own joint order)
    actions_metadata.json   stage names and the skill calls with their start/end times
    skill_calls.json        the skill sequence that produced the demonstration
"""
import json
import subprocess
from pathlib import Path

import numpy as np

GRIPPER = 7


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def read_rgb(path):
    """All frames of an RGB video as (N, H, W, 3) uint8."""
    import imageio.v2 as imageio
    with imageio.get_reader(str(path)) as reader:
        return np.stack(list(reader))


def read_depth(path, width=640, height=480):
    """All frames of a depth video as (N, H, W) float32 metres (no return -> nan)."""
    raw = subprocess.run([_ffmpeg(), '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'gray16le', '-'],
                         capture_output=True, check=True).stdout
    mm = np.frombuffer(raw, '<u2').reshape(-1, height, width).astype(np.float32)
    mm[mm == 0] = np.nan
    return mm / 1000.0


def depth_to_rgb(depth, maximum=8.0):
    """Colour a depth image (metres) for display: purple near, yellow far, black = no return."""
    valid = np.isfinite(depth) & (depth > 0)
    t = np.clip(np.where(valid, depth, 0) / maximum, 0, 1)
    anchors = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)
    x = t * 4
    i = np.minimum(x.astype(int), 3)
    f = (x - i)[..., None]
    rgb = anchors[i] * (1 - f) + anchors[i + 1] * f
    rgb[~valid] = 0
    return rgb.astype(np.uint8)


def load_actions(episode):
    folder = Path(episode) / 'recording'
    if not (folder / 'actions.npz').exists():
        raise FileNotFoundError(f'{folder}/actions.npz missing: run scripts/download.py --actions')
    with np.load(folder / 'actions.npz') as a:
        actions = {k: a[k] for k in a.files}
    actions['metadata'] = json.loads((folder / 'actions_metadata.json').read_text())
    return actions


def replay_step(env, ctrl, i):
    """Apply recorded command i for one physics step.

    The generator sometimes re-wrapped the base yaw by a full turn, changing the yaw command and the yaw joint
    together (the same pose). Only the command is recorded, so the joint is shifted by the same full turn here;
    otherwise the base would spin 360 degrees in one step.
    """
    if i > 0:
        jump = ctrl[i, 10] - ctrl[i - 1, 10]
        turns = np.round(jump / (2 * np.pi))
        if turns and abs(jump - turns * 2 * np.pi) < 1e-3:
            env.data.qpos[env.base_q[2]] += turns * 2 * np.pi
    env.step_ctrl(ctrl[i])


def policy_actions(env, actions, hz=10):
    """Recorded commands sampled at `hz`, in the env's 11-number action format (useful as training targets)."""
    times = np.arange(0, actions['time'][-1], 1.0 / hz)
    rows = np.searchsorted(actions['time'], times)
    x0, y0, th0 = env.start
    c, s = np.cos(th0), np.sin(th0)
    out = []
    for ctrl in actions['ctrl'][rows]:
        dx, dy = ctrl[8] - x0, ctrl[9] - y0
        out.append(np.r_[ctrl[0:7], ctrl[7] / 255.0, c * dx + s * dy, -s * dx + c * dy,
                         (ctrl[10] - th0 + np.pi) % (2 * np.pi) - np.pi])
    return times, np.array(out)
