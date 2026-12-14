#!/usr/bin/env python3
"""Option B: load an episode in MuJoCo and re-run its recorded actions (needs `download.py --actions`).

    python scripts/replay.py data/episodes/fine_tuning/<episode> --video replay.mp4   # render the robot cameras
    python scripts/replay.py data/episodes/fine_tuning/<episode> --viewer             # watch live (needs a screen)
    python scripts/replay.py data/episodes/fine_tuning/<episode>                      # just run and score

The recorded commands are applied before every 2 ms physics step, exactly as recorded (including the gripper
force limit in force at each step). At the end it prints the task score, so you can see the demonstration
reach the goal in this scene.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('episode')
p.add_argument('--video', help='save the head | wrist cameras at 25 fps to this mp4')
p.add_argument('--viewer', action='store_true', help='open the interactive MuJoCo viewer')
p.add_argument('--seconds', type=float, help='only the first N simulated seconds')
args = p.parse_args()
if not args.viewer:
    os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np  # noqa: E402
from epimem_eval import EpiMemEnv  # noqa: E402
from epimem_eval.recording import load_actions, replay_step, GRIPPER  # noqa: E402

env = EpiMemEnv(args.episode, render=bool(args.video))
actions = load_actions(args.episode)
print(env.task['task'], '|', env.task['instruction'])
ctrl, force = actions['ctrl'], actions['forcerange']
n = len(ctrl) if not args.seconds else min(len(ctrl), int(args.seconds / env.model.opt.timestep))
writer = viewer = None
if args.video:
    import imageio.v2 as imageio
    writer = imageio.get_writer(args.video, fps=25, macro_block_size=1)
if args.viewer:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
frame_every = int(round(1 / (25 * env.model.opt.timestep)))     # 25 fps
started = time.time()
for i in range(n):
    env.model.actuator_forcerange[GRIPPER] = force[i, GRIPPER]
    replay_step(env, ctrl, i)
    if writer and i % frame_every == 0:
        writer.append_data(np.hstack([env.render('nav'), env.render('wrist')]))
    if viewer and i % 20 == 0:
        if not viewer.is_running():
            break
        viewer.sync()
        time.sleep(max(0.0, env.data.time - (time.time() - started)))    # real time
if writer:
    writer.close()
    print('saved', args.video)
score = env.score()
print(f'replayed {env.data.time:.1f} simulated s: success={score["success"]} progress={score["progress"]} checks={score["checks"]}')
