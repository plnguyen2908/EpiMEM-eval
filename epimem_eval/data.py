"""Download the evaluation data from Hugging Face and list episodes."""
import subprocess
from pathlib import Path

HF_REPO = 'plnguyen2908/EpiMEM-eval'
SPLITS = ('test_same_map', 'test_new_map', 'dev_same_map', 'dev_new_map', 'fine_tuning')


def download(root='data', splits=SPLITS, repo=HF_REPO, revision='main'):
    """Fetch assets + the chosen splits into root/ and unpack them. Re-running skips finished parts."""
    from huggingface_hub import hf_hub_download
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for part in ['assets', *[f'episodes_{s}' for s in splits]]:
        done = root / f'.{part}.done'
        if done.exists():
            continue
        archive = hf_hub_download(repo, f'{part}.tar', repo_type='dataset', revision=revision, local_dir=root / 'downloads')
        print('unpacking', part, flush=True)
        subprocess.run(['tar', '-xf', archive, '-C', str(root)], check=True)
        Path(archive).unlink()
        done.touch()
    return root


def list_episodes(root='data', split='test_same_map', task=None):
    folders = sorted(p.parent for p in (Path(root) / 'episodes' / split).glob('*/task.json'))
    if task:
        import json
        folders = [f for f in folders if json.loads((f / 'task.json').read_text())['task'] == task]
    return folders
