# EpiMem-eval

Load the EpiMem benchmark episodes in MuJoCo, look at them, and evaluate any policy (VLA or other) on them.
Only needs `mujoco`, `numpy` and a few small packages. No simulator code from the main project.

## What is in the benchmark

A mobile manipulator (Franka arm + Robotiq gripper on a holonomic base) does household tasks in multi-room houses.

| Task | Instruction (example) |
|---|---|
| `set_table` | Set the dining table for 2 people. Give each place setting one bowl and one cup. |
| `clear_and_store` | Clear the bowls and cups from the dining table. Put the bowls in the kitchen cabinet and the cups in the drawer. |
| `prepare_and_serve_meal` | Run the microwave with the food container inside for at least 30 seconds. Bring it and the cold drink from the fridge to the dining table. |
| `unpack_and_sort_groceries` | Put the drinks and small boxes into the purple and orange baskets on the kitchen counter. |
| `warm_two_pots` | Heat both pots on separate burners for at least 30 seconds, turn the burners off, bring the pots to the dining table. |

(Shortened here; the full text is `obs['instruction']`.)

| Split | Episodes | Houses |
|---|---|---|
| `test_same_map` | 200 (40 per task) | the same houses as the history (memory) episodes |
| `test_new_map` | 100 (20 per task) | new houses, never seen |
| `dev_same_map`, `dev_new_map` | 25 each | for trying things out; do not report these |
| `fine_tuning` | 500 (100 per task) | the history episodes: the memory of the same-map tests, and training data |

These are all 850 episodes of the v4 dataset.

Every episode has a 900 s simulated-time limit.

## 1. Install

```bash
git clone https://github.com/plnguyen2908/EpiMEM-eval.git
cd EpiMEM-eval
python -m venv .venv && source .venv/bin/activate     # Python 3.10 or newer
pip install -r requirements.txt
```

The scenes need exactly `mujoco==3.5.0`; the loader stops with a clear message otherwise.
On a server without a screen, rendering uses EGL (`MUJOCO_GL=egl`, set automatically by the scripts).

## 2. Download the data

```bash
python scripts/download.py                          # all 850 episodes into ./data
python scripts/download.py --splits dev_same_map    # just the 25 dev episodes, to start
python scripts/download.py --splits test_same_map test_new_map   # only the test sets
```

Sizes: everything 17 GB (history 9.5 GB, tests 6.2 GB, dev 1.1 GB, shared assets 0.4 GB), from
[`plnguyen2908/EpiMEM-eval`](https://huggingface.co/datasets/plnguyen2908/EpiMEM-eval).
You get `data/assets/` (meshes and textures shared by all scenes) and one folder per episode in
`data/episodes/<split>/<episode>/`.

Every episode was also recorded when it was generated (a scripted robot doing the task successfully).
Add `--videos` and/or `--actions` to get those recordings, see "Recorded episodes" below. They are large
(videos 182 GB, actions 59 GB for all 850), so pick splits and tasks:

```bash
python scripts/download.py --splits dev_same_map --videos --actions          # 25 dev episodes, everything
python scripts/download.py --splits fine_tuning --tasks set_table --videos   # one task's history videos
```

## 3. Look at an episode

```bash
python scripts/view.py --list --split dev_same_map                          # episodes and their instructions
python scripts/view.py data/episodes/dev_same_map/<episode> --image a.png   # top view + the two robot cameras
python scripts/view.py data/episodes/dev_same_map/<episode>                 # interactive MuJoCo viewer (needs a screen)
```

## 4. Recorded episodes: two ways to look at them

**A. Watch the videos** (`--videos`). Each episode gets `recording/nav_rgb.mp4` and `recording/wrist_rgb.mp4`
(open them in any player) plus depth videos. To see all four in one video:

```bash
python scripts/watch.py data/episodes/dev_same_map/<episode> --speed 4     # -> <episode>_cameras.mp4
```

**B. Re-run the actions in MuJoCo** (`--actions`). Loads the scene and applies the recorded commands step by
step, so you can watch from any angle, render new cameras, or change things and see what happens:

```bash
python scripts/replay.py data/episodes/dev_same_map/<episode> --viewer           # live, needs a screen
python scripts/replay.py data/episodes/dev_same_map/<episode> --video replay.mp4  # render the robot cameras
```

It prints the task score at the end. All 50 dev episodes replay to success (checked). In Python,
`epimem_eval.recording` reads the videos (`read_rgb`, `read_depth`) and actions (`load_actions`), and
`policy_actions(env, actions, hz=10)` turns the recorded commands into the 11-number action format below,
e.g. as training targets.

## 5. Evaluate a policy

Check the setup with the built-in policy that does nothing (it should score 0):

```bash
python scripts/run_eval.py --split dev_same_map --limit 2 --max-seconds 30 --video
```

Then write your own. A policy is a class with two methods; copy `examples/my_policy.py`:

```python
from epimem_eval import Policy

class MyPolicy(Policy):
    def reset(self, task):          # once per episode: task['instruction'], task['task'], ...
        ...
    def act(self, obs):             # called 10 times per simulated second
        return action               # 11 numbers, see below
```

```bash
python scripts/run_eval.py --policy examples/my_policy.py:MyPolicy --split test_same_map --video
```

**Model in another environment or on a GPU machine?** Serve it over HTTP and point the evaluation at it:

```bash
# where the model runs (needs numpy + this repo)
python examples/serve_policy.py --policy my_vla.py:MyVLA --port 8000
# where the simulator runs
python scripts/run_eval.py --policy epimem_eval.policy:RemotePolicy --policy-arg url=http://gpu-node:8000
```

Results go to `results/<split>-<time>/`: one `<episode>.json` per episode (success, each goal check,
progress, simulated seconds), `<episode>.mp4` with `--video`, and `summary.json` with success rates per task.
Re-running with the same `--out` skips finished episodes.

Useful options: `--task set_table`, `--episode <name>`, `--limit N`, `--control-hz 10`, `--image-size 480 640`.

## Observations

| Key | Shape | Meaning |
|---|---|---|
| `instruction` | str | the task in words |
| `nav_rgb`, `nav_depth` | (480, 640, 3) uint8, (480, 640) float32 | head camera on the mast; depth in metres |
| `wrist_rgb`, `wrist_depth` | same | camera on the wrist |
| `arm_qpos` | (7,) | arm joint angles (rad) |
| `gripper` | float | 0 = open, 1 = closed |
| `base_pose` | (3,) | x, y (m), yaw (rad) relative to where the robot started (like wheel odometry) |
| `time` | float | simulated seconds |

## Actions

11 numbers, all **absolute targets**, sent at `--control-hz` (default 10 Hz):

| Index | Meaning |
|---|---|
| 0–6 | arm joint angles (rad) |
| 7 | gripper: 0 = open, 1 = closed |
| 8–10 | base x, y (m) and yaw (rad), in the same start frame as `obs['base_pose']` |

Position controllers track the targets; between two policy calls the target moves in a straight line from the
old to the new value. Keep consecutive targets close (e.g. base under ~0.1 m per step at 10 Hz).
A good starting action is "stay where you are":
`np.concatenate([obs['arm_qpos'], [obs['gripper']], obs['base_pose']])`.

## Scoring

Success means every goal of the task holds at the end (bowls and cups on the dining table, cabinet and drawer
closed, food heated long enough, gripper empty, and so on). The check is semantic: any valid placement counts,
not one exact pose. `progress` is the fraction of the task's steps that are done.

The episode ends at 900 simulated seconds (or `--max-seconds`). It is scored at that moment.

**Rules for a fair result:** the policy may use only the observation above (and the memory below).
Do not read the MuJoCo model/state, the room cameras in the scene (`history_*_wall_camera`), or the scorer's output.

## Memory (optional)

EpiMem is about using past experience in the same house. `task.json` in each same-map episode lists
`memory_history_episodes`: the earlier episodes of the same task in the same house. Each entry's `id` is a
folder in `data/episodes/fine_tuning/`, so you can load that past scene the same way, and its recorded
camera videos and actions come with `download.py --splits fine_tuning --videos --actions`.
New-map episodes have no history.

## Python API

```python
from epimem_eval import EpiMemEnv, list_episodes

episode = list_episodes('data', 'dev_same_map')[0]
env = EpiMemEnv(episode)              # control_hz=10, image_size=(480, 640)
obs = env.reset()
while not env.done:
    action = my_model(obs)
    obs, done, info = env.step(action)
print(env.score())                    # {'success': ..., 'checks': {...}, 'progress': ...}
env.close()
```

`load_episode(folder)` gives the plain `(mujoco.MjModel, mujoco.MjData, task)` if you want to drive MuJoCo yourself.

## Speed

On our machine (EGL rendering): loading an episode takes about 6 s, and one simulated second with
images at 10 Hz takes about 0.4–0.7 s, so a full 900 s episode is 6–10 minutes plus your model's time. Run several episodes in parallel (one process each) for a full split.

## How the scenes were made

Each episode was exported from the main simulator project: the house, objects and robot as MuJoCo XML, plus the
few compiled values XML cannot hold (saved physics parameters, controller gains, the per-task gripper force).
Every export was checked to give a model identical to the evaluation model, array by array, and the same
1000-step rollout. The scorer in `epimem_eval/scoring/` is the project's scorer, copied unchanged.
