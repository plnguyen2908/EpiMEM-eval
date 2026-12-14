#!/usr/bin/env python3
"""Look at an episode.

    python scripts/view.py data/episodes/test_same_map/<episode>            # interactive MuJoCo viewer (needs a display)
    python scripts/view.py data/episodes/test_same_map/<episode> --image a.png   # no display: top view + robot cameras
    python scripts/view.py --list --split test_same_map                     # list episodes with their instructions
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('episode', nargs='?')
    p.add_argument('--image', help='save a picture instead of opening the viewer')
    p.add_argument('--list', action='store_true')
    p.add_argument('--data', default='data')
    p.add_argument('--split', default='test_same_map')
    args = p.parse_args()

    if args.list:
        from epimem_eval import list_episodes, load_task
        for folder in list_episodes(args.data, args.split):
            t = load_task(folder)
            print(f'{folder.name:55s} {t["task"]:28s} rooms={t.get("room_count")}  {t["instruction"][:90]}')
        return
    if not args.episode:
        p.error('give an episode folder or --list')

    if args.image:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    import numpy as np
    from epimem_eval import load_episode
    model, data, task = load_episode(args.episode)
    print(task['task'], '|', task['instruction'])

    if not args.image:
        import mujoco.viewer
        mujoco.viewer.launch(model, data)      # physics runs; robot holds its start pose
        return

    import imageio.v2 as imageio
    h, w = 480, 640
    model.vis.global_.offwidth, model.vis.global_.offheight = max(model.vis.global_.offwidth, 960), max(model.vis.global_.offheight, 960)
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    option.sitegroup[:] = 0
    with mujoco.Renderer(model, 960, 960) as top:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        static = [g for g in range(model.ngeom) if model.body_weldid[model.geom_bodyid[g]] == 0 and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        lo, hi = data.geom_xpos[static].min(0), data.geom_xpos[static].max(0)   # the house, without the ground plane
        cam.lookat[:] = (lo + hi) / 2
        cam.distance = 1.1 * max(hi[:2] - lo[:2]) / (2 * np.tan(np.radians(model.vis.global_.fovy) / 2)) + hi[2]
        cam.elevation, cam.azimuth = -90, 90
        top.update_scene(data, camera=cam, scene_option=option)
        overview = top.render()
    with mujoco.Renderer(model, h, w) as r:
        views = []
        for name in ('robot_0/navigation_cam', 'robot_0/wrist_cam'):
            r.update_scene(data, camera=name, scene_option=option)
            views.append(r.render())
    right = np.vstack(views)                                     # 960 x 640
    imageio.imwrite(args.image, np.hstack([overview, right]))
    print('saved', args.image)


if __name__ == '__main__':
    main()
