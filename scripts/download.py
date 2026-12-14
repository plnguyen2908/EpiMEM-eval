#!/usr/bin/env python3
"""Download the evaluation data (scenes, assets, task files) from Hugging Face.

    python scripts/download.py                        # everything, ~N GB, into ./data
    python scripts/download.py --splits dev_same_map  # only the small dev split (25 episodes)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epimem_eval.data import HF_REPO, SPLITS, download  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--root', default='data')
p.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS)
p.add_argument('--repo', default=HF_REPO)
p.add_argument('--revision', default='main')
args = p.parse_args()
download(args.root, args.splits, args.repo, args.revision)
print('done:', args.root)
