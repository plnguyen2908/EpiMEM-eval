"""Template: put your model here.

    python scripts/run_eval.py --policy examples/my_policy.py:MyPolicy --split dev_same_map --limit 1 --video

This example only shows how to build actions: it turns the base slowly in place and opens/closes the
gripper. Replace act() with your model's inference.
"""
import numpy as np

from epimem_eval import Policy


class MyPolicy(Policy):
    def reset(self, task):
        print('task:', task['task'], '|', task['instruction'])
        self.action = None

    def act(self, obs):
        # obs: nav_rgb, nav_depth, wrist_rgb, wrist_depth, arm_qpos (7), gripper (0..1), base_pose (x, y, yaw), time
        if self.action is None:                            # start from where the robot is: arm, gripper, base
            self.action = np.concatenate([obs['arm_qpos'], [obs['gripper']], obs['base_pose']])
        a = self.action.copy()
        a[10] = obs['base_pose'][2] + 0.05                 # base yaw target: turn left ~0.5 rad/s at 10 Hz
        a[7] = 1.0 if int(obs['time']) % 4 < 2 else 0.0   # close / open the gripper every 2 s
        return a
