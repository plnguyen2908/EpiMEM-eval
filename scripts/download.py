#!/usr/bin/env python3
"""Download the data from Hugging Face (plnguyen2908/EpiMEM-eval) into ./data.

    python scripts/download.py                                     # scenes of all 850 episodes (17 GB)
    python scripts/download.py --splits dev_same_map               # scenes of the 25 dev episodes
    python scripts/download.py --splits fine_tuning --tasks set_table --videos    # + recorded camera videos
    python scripts/download.py --splits fine_tuning --tasks set_table --actions   # + recorded actions (for replay)

Scenes are always downloaded. --videos and --actions add the recordings; use --splits/--tasks to keep it small.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epimem_eval.data import HF_REPO, SPLITS, TASKS, download  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--root', default='data')
p.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS)
p.add_argument('--tasks', nargs='+', default=list(TASKS), choices=TASKS, help='which tasks for --videos/--actions')
p.add_argument('--videos', action='store_true', help='recorded head and wrist camera videos (RGB + depth)')
p.add_argument('--actions', action='store_true', help='recorded actions, to replay in MuJoCo')
p.add_argument('--repo', default=HF_REPO)
p.add_argument('--revision', default='main')
args = p.parse_args()
download(args.root, args.splits, args.repo, args.revision, videos=args.videos, actions=args.actions, tasks=args.tasks)
print('done:', args.root)
