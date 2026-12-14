#!/usr/bin/env python3
"""Run a policy on EpiMem episodes and score it.

    python scripts/run_eval.py --policy examples/my_policy.py:MyPolicy --split test_same_map --limit 5 --video

Writes <out>/<episode>.json per episode (success, goal checks, progress, time) and <out>/summary.json.
With --video it also saves <out>/<episode>.mp4 (navigation | wrist camera).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from epimem_eval import EpiMemEnv, list_episodes, load_policy  # noqa: E402


def parse_kwargs(items):
    out = {}
    for item in items or []:
        key, value = item.split('=', 1)
        out[key] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='data', help='folder made by scripts/download.py')
    p.add_argument('--split', default='test_same_map', help='test_same_map | test_new_map | dev_same_map | dev_new_map')
    p.add_argument('--task', help='only this task, e.g. set_table')
    p.add_argument('--episode', action='append', help='episode folder name(s); default: all in the split')
    p.add_argument('--limit', type=int, help='only the first N episodes')
    p.add_argument('--policy', default='epimem_eval.policy:HoldPolicy', help="'module:Class' or 'file.py:Class'")
    p.add_argument('--policy-arg', action='append', help='key=value passed to the policy constructor')
    p.add_argument('--control-hz', type=float, default=10, help='policy calls per simulated second')
    p.add_argument('--image-size', type=int, nargs=2, default=(480, 640), metavar=('H', 'W'))
    p.add_argument('--max-seconds', type=float, help='stop each episode earlier than its 900 s limit')
    p.add_argument('--video', action='store_true')
    p.add_argument('--out', default=None, help='results folder (default results/<split>-<time>)')
    args = p.parse_args()

    episodes = list_episodes(args.data, args.split, args.task)
    if args.episode:
        episodes = [e for e in episodes if e.name in set(args.episode)]
    if args.limit:
        episodes = episodes[:args.limit]
    if not episodes:
        sys.exit(f'no episodes found in {args.data}/episodes/{args.split}')
    out = Path(args.out or f'results/{args.split}-{time.strftime("%Y%m%d-%H%M%S")}')
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(episodes)} episodes -> {out}', flush=True)

    results = []
    for n, folder in enumerate(episodes, 1):
        if (out / f'{folder.name}.json').exists():
            results.append(json.loads((out / f'{folder.name}.json').read_text()))
            continue
        started = time.time()
        env = EpiMemEnv(folder, image_size=tuple(args.image_size), control_hz=args.control_hz)
        policy = load_policy(args.policy, env=env, **parse_kwargs(args.policy_arg))
        policy.reset(dict(env.task))
        obs = env.reset()
        limit = min(env.time_limit, args.max_seconds or env.time_limit)
        writer = None
        if args.video:
            import imageio.v2 as imageio
            writer = imageio.get_writer(out / f'{folder.name}.mp4', fps=args.control_hz, macro_block_size=1)
        error = None
        try:
            while obs['time'] < limit:
                if writer:
                    writer.append_data(np.hstack([obs['nav_rgb'], obs['wrist_rgb']]))
                obs, done, _ = env.step(policy.act(obs))
                if done:
                    break
        except Exception as exc:  # a crashing policy fails the episode; the run goes on
            error = f'{type(exc).__name__}: {exc}'
            print('  policy error:', error, flush=True)
        if writer:
            writer.close()
        score = env.score()
        row = dict(episode=folder.name, task=env.task['task'], split=args.split, room_count=env.task.get('room_count'),
                   success=score['success'], progress=score['progress'], checks=score['checks'],
                   sim_seconds=round(obs['time'], 2), policy_calls=env.steps, wall_seconds=round(time.time() - started, 1),
                   error=error)
        env.close()
        (out / f'{folder.name}.json').write_text(json.dumps(row, indent=1))
        results.append(row)
        print(f'[{n}/{len(episodes)}] {folder.name}: success={row["success"]} progress={row["progress"]} '
              f'({row["sim_seconds"]} sim s, {row["wall_seconds"]} wall s)', flush=True)

    by_task = {}
    for r in results:
        by_task.setdefault(r['task'], []).append(r)
    summary = dict(episodes=len(results), success_rate=float(np.mean([r['success'] for r in results])),
                   mean_progress=float(np.mean([r['progress'] or 0 for r in results])),
                   by_task={t: dict(episodes=len(rs), success_rate=float(np.mean([r['success'] for r in rs])),
                                    mean_progress=float(np.mean([r['progress'] or 0 for r in rs])))
                            for t, rs in sorted(by_task.items())},
                   policy=args.policy, control_hz=args.control_hz)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
