import gymnasium as gym
import lbforaging  # noqa: registers Foraging-* envs with gymnasium
import rware  # noqa: registers rware-* envs
import environments.foresttemple # noqa
import torch
from gymnasium.wrappers import RecordVideo, TimeLimit

from a2c import A2C
from wrappers import RecordEpisodeStatistics, RenderRGB

model_id = "20261207-182100-5087/u375000"
env_name = "ForestTemple-10x10-2p-2f-2c-v0"
time_limit = 25  # 25 for LBF, 500 for rware

EPISODES = 5

env = gym.make(env_name)
agents = [
    A2C(i, osp, asp, 0.1, 0.1, False, 1, 1, "cpu")
    for i, (osp, asp) in enumerate(zip(env.observation_space, env.action_space))
]
for agent in agents:
    agent.restore("results/trained_models/" + model_id + f"/agent{agent.agent_id}")

for ep in range(EPISODES):
    env = gym.make(env_name, render_mode="rgb_array")
    env = RecordVideo(RenderRGB(env), f"results/video/{model_id}/video_ep{ep + 1}")
    env = TimeLimit(env, time_limit)
    env = RecordEpisodeStatistics(env)

    obs, info = env.reset()
    done = False

    while not done:
        obs = [torch.from_numpy(o) for o in obs]
        _, actions, _, _ = zip(*[agent.model.act(obs[agent.agent_id], None, None) for agent in agents])
        actions = [a.item() for a in actions]
        obs, _, terminated, truncated, info = env.step(actions)
        done = terminated or truncated
    env.close()
    print("--- Episode Finished ---")
    print(f"Episode rewards: {sum(info['episode_reward'])}")
    print(info)
    print(" --- ")
