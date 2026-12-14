"""Policy interface. Any model works: write a class with reset() and act()."""
import importlib
import importlib.util
import io
import json
import urllib.request

import numpy as np


class Policy:
    def reset(self, task):
        """Called once per episode. task: dict with 'task', 'instruction', 'memory_history_episodes', ..."""

    def act(self, obs):
        """Return an 11-number action (see epimem_eval/env.py). obs['instruction'] holds the task text."""
        raise NotImplementedError


class HoldPolicy(Policy):
    """Keeps the robot still. Useful to check the setup (it should score 0)."""

    def __init__(self, env=None):
        self.env = env

    def act(self, obs):
        return self.env.current_action()


class RemotePolicy(Policy):
    """Sends each observation to a policy server over HTTP (see examples/serve_policy.py).

    Use it when the model lives in another Python environment or on another machine:
        --policy epimem_eval.policy:RemotePolicy --policy-arg url=http://gpu-node:8000
    """

    def __init__(self, url='http://127.0.0.1:8000', timeout=120):
        self.url, self.timeout = url.rstrip('/'), float(timeout)

    def _post(self, path, payload):
        request = urllib.request.Request(self.url + path, data=payload, method='POST',
                                         headers={'Content-Type': 'application/octet-stream'})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def reset(self, task):
        self._post('/reset', json.dumps(task).encode())

    def act(self, obs):
        return np.asarray(json.loads(self._post('/act', pack(obs)))['action'], dtype=float)


def pack(obs):
    """Observation dict -> bytes (numpy .npz; the instruction is stored as a string array)."""
    buffer = io.BytesIO()
    np.savez(buffer, **{k: np.asarray(v) for k, v in obs.items()})
    return buffer.getvalue()


def unpack(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        obs = {k: arrays[k] for k in arrays.files}
    obs['instruction'] = str(obs['instruction'])
    for key in ('gripper', 'time'):
        if key in obs:
            obs[key] = float(obs[key])
    return obs


def load_policy(spec, env=None, **kwargs):
    """'package.module:Class' or 'path/to/file.py:Class' -> instance. Classes that take `env` receive it."""
    target, name = spec.rsplit(':', 1)
    if target.endswith('.py'):
        module_spec = importlib.util.spec_from_file_location('user_policy', target)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    cls = getattr(module, name)
    import inspect
    if 'env' in inspect.signature(cls).parameters:
        kwargs['env'] = env
    return cls(**kwargs)
