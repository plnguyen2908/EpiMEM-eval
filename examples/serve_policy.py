"""Serve a policy over HTTP so the evaluation can call a model running in another environment or machine.

On the GPU machine (your model's Python environment, needs only numpy + this repo):
    python examples/serve_policy.py --policy examples/my_policy.py:MyPolicy --port 8000
On the evaluation side:
    python scripts/run_eval.py --policy epimem_eval.policy:RemotePolicy --policy-arg url=http://gpu-node:8000

Protocol: POST /reset with the task JSON; POST /act with the observation as a numpy .npz -> {"action": [11 numbers]}.
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epimem_eval.policy import load_policy, unpack  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--policy', required=True)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    policy = load_policy(args.policy)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/reset':
                policy.reset(json.loads(body))
                reply = {'ok': True}
            elif self.path == '/act':
                reply = {'action': np.asarray(policy.act(unpack(body)), dtype=float).tolist()}
            else:
                self.send_error(404)
                return
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    print(f'serving {args.policy} on http://{args.host}:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
