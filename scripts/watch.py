#!/usr/bin/env python3
"""Option A: watch the recorded robot cameras of an episode (needs `download.py --videos`).

    python scripts/watch.py data/episodes/fine_tuning/<episode>                # writes <episode>_cameras.mp4
    python scripts/watch.py data/episodes/fine_tuning/<episode> --out a.mp4

The raw files can also be opened directly in any video player: <episode>/recording/nav_rgb.mp4 and wrist_rgb.mp4.
This script puts the four streams in one 2x2 video: head RGB | head depth on top, wrist RGB | wrist depth below.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
from epimem_eval import load_task  # noqa: E402
from epimem_eval.recording import read_depth, depth_to_rgb  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('episode')
p.add_argument('--out')
p.add_argument('--speed', type=float, default=1.0, help='playback speed, e.g. 4 for 4x')
args = p.parse_args()

episode = Path(args.episode)
rec = episode / 'recording'
if not (rec / 'nav_rgb.mp4').exists():
    sys.exit(f'{rec}/nav_rgb.mp4 missing: run scripts/download.py --videos')
task = load_task(episode)
print(task['task'], '|', task['instruction'])
nav_d, wrist_d = read_depth(rec / 'nav_depth.mkv'), read_depth(rec / 'wrist_depth.mkv')   # 5 fps
out = args.out or f'{episode.name}_cameras.mp4'
step = max(1, int(round(args.speed)))
with imageio.get_reader(str(rec / 'nav_rgb.mp4')) as nav, imageio.get_reader(str(rec / 'wrist_rgb.mp4')) as wrist, \
        imageio.get_writer(out, fps=25 * args.speed / step, macro_block_size=1) as writer:
    for i, (a, b) in enumerate(zip(nav, wrist)):
        if i % step:
            continue
        j = min(i // 5, len(nav_d) - 1)
        writer.append_data(np.vstack([np.hstack([a, depth_to_rgb(nav_d[j])]), np.hstack([b, depth_to_rgb(wrist_d[j])])]))
print('saved', out)
