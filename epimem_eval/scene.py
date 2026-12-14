"""Load one EpiMem episode into MuJoCo.

Each episode folder holds:
    scene.xml.gz          the house, objects and robot (asset paths point into <data>/assets)
    overrides.npz         compiled values the XML cannot store (saved physics, controller settings)
    overrides_struct.json the same for model options
    initial_state.npz     the starting physics state
    task.json             task name, instruction, limits, memory list
    config.json, task_manifest.json, initial_snapshot.json   used only by the scorer
"""
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np


def apply_overrides(model, arrays, struct):
    """Write the exported compiled values into a model compiled from scene.xml."""
    for key in arrays:
        if not key.endswith('.idx'):
            continue
        field = key[:-4]
        target = getattr(model, field)
        flat = target.reshape(-1)
        flat[arrays[key]] = arrays[field + '.val']
        if not np.shares_memory(flat, target):
            target[...] = flat.reshape(target.shape)
    for key, value in struct.items():
        *path, name = key.split('.')
        obj = model
        for part in path:
            obj = getattr(obj, part)
        current = getattr(obj, name)
        if isinstance(current, np.ndarray):
            current[...] = value
        elif isinstance(current, (bool, np.bool_)):
            setattr(obj, name, bool(value))
        elif isinstance(current, int):
            setattr(obj, name, int(value))
        else:
            setattr(obj, name, float(value))


def data_root(episode):
    """The data folder (the one holding assets/) for an episode folder."""
    for parent in Path(episode).resolve().parents:
        if (parent / 'assets').is_dir():
            return parent
    raise FileNotFoundError(f'no assets/ folder above {episode}')


def load_task(episode):
    return json.loads((Path(episode) / 'task.json').read_text())


def load_episode(episode):
    """Return (model, data, task) at the episode's starting state."""
    episode = Path(episode)
    task = load_task(episode)
    if task['mujoco_version'] != mujoco.__version__:
        raise RuntimeError(f'episode exported with mujoco {task["mujoco_version"]}, installed {mujoco.__version__}; '
                           f'pip install mujoco=={task["mujoco_version"]}')
    with gzip.open(episode / 'scene.xml.gz', 'rt') as f:
        xml = f.read().replace('@PKG@/', str(data_root(episode)) + '/')
    model = mujoco.MjModel.from_xml_string(xml)
    with np.load(episode / 'overrides.npz') as arrays:
        apply_overrides(model, dict(arrays), json.loads((episode / 'overrides_struct.json').read_text()))
    data = mujoco.MjData(model)
    with np.load(episode / 'initial_state.npz') as saved:
        mujoco.mj_setState(model, data, saved['state'], int(saved['state_type']))
    mujoco.mj_forward(model, data)
    return model, data, task
