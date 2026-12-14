"""Download the data from Hugging Face and list episodes."""
import json
import subprocess
from pathlib import Path

HF_REPO = 'plnguyen2908/EpiMEM-eval'
SPLITS = ('test_same_map', 'test_new_map', 'dev_same_map', 'dev_new_map', 'fine_tuning')
TASKS = ('set_table', 'clear_and_store', 'prepare_and_serve_meal', 'unpack_and_sort_groceries', 'warm_two_pots')


def download(root='data', splits=SPLITS, repo=HF_REPO, revision='main', videos=False, actions=False, tasks=TASKS):
    """Fetch scenes (always), and optionally recorded videos / actions, into root/. Re-running skips finished parts.

    Scenes: assets.tar + episodes_<split>.tar. Recordings: videos/videos_<split>_<task>.tar and
    actions/actions_<split>_<task>.tar, unpacked into each episode's recording/ folder.
    """
    from huggingface_hub import hf_hub_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    parts = ['assets.tar', *[f'episodes_{s}.tar' for s in splits]]
    for kind, wanted in (('videos', videos), ('actions', actions)):
        if wanted:
            parts += [f'{kind}/{kind}_{s}_{t}.tar' for s in splits for t in tasks]
    for part in parts:
        done = root / f'.{part.replace("/", "_")}.done'
        if done.exists():
            continue
        print('downloading', part, flush=True)
        archive = hf_hub_download(repo, part, repo_type='dataset', revision=revision, local_dir=root / 'downloads')
        print('unpacking', part, flush=True)
        subprocess.run(['tar', '-xf', archive, '-C', str(root)], check=True)
        Path(archive).unlink()
        done.touch()
    return root


def list_episodes(root='data', split='test_same_map', task=None):
    folders = sorted(p.parent for p in (Path(root) / 'episodes' / split).glob('*/task.json'))
    if task:
        folders = [f for f in folders if json.loads((f / 'task.json').read_text())['task'] == task]
    return folders
