import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo, TimeLimit

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper
from wrappers import RenderRGB


class MADummyVecEnv(DummyVecEnv):
    def __init__(self, env_fns):
        super().__init__(env_fns)
        agents = len(self.observation_space)
        # change this because we want >1 reward
        self.buf_rews = np.zeros((self.num_envs, agents), dtype=np.float32)


def make_env(env_id, rank, time_limit, wrappers, monitor_dir):
    def _thunk():

        env = gym.make(
            env_id,
            render_mode="rgb_array" if monitor_dir else None,
            disable_env_checker=True,  # checker expects scalar rewards; MA envs return one per agent
        )

        if time_limit:
            env = TimeLimit(env, time_limit)
        for wrapper in wrappers:
            env = wrapper(env)

        if monitor_dir:
            env = RecordVideo(RenderRGB(env), monitor_dir, lambda ep: ep == 0, name_prefix=str(rank))

        return env

    return _thunk


def make_vec_envs(
        env_name, seed, dummy_vecenv, parallel, time_limit, wrappers, device, monitor_dir=None
):
    envs = [
        make_env(env_name, i, time_limit, wrappers, monitor_dir) for i in range(parallel)
    ]

    if dummy_vecenv or len(envs) == 1 or monitor_dir:
        envs = MADummyVecEnv(envs)
    else:
        envs = SubprocVecEnv(envs, start_method="fork")

    envs.seed(seed)
    envs = VecPyTorch(envs, device)
    return envs


class VecPyTorch(VecEnvWrapper):
    def __init__(self, venv, device):
        super(VecPyTorch, self).__init__(venv)
        self.device = device

    def reset(self):
        obs = self.venv.reset()
        return [torch.from_numpy(o).float().to(self.device) for o in obs]

    def step_async(self, actions):
        actions = [a.squeeze().cpu().numpy() for a in actions]
        actions = list(zip(*actions))
        return self.venv.step_async(actions)

    def step_wait(self):
        obs, rew, done, info = self.venv.step_wait()
        return (
            [torch.from_numpy(o).float().to(self.device) for o in obs],
            torch.from_numpy(rew).float().to(self.device),
            torch.from_numpy(done).float().to(self.device),
            info,
        )
