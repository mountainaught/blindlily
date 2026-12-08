import ast
import inspect
import logging
import os
import shutil
import sys
import time
from collections import deque
from os import path

import lbforaging  # noqa
import numpy as np
import rware  # noqa
import environments.foresttemple # noqa
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

import utils
from a2c import config as algorithm
from batched import BatchedSEAC
from envs import make_vec_envs
from wrappers import RecordEpisodeStatistics

logging.basicConfig(
    level=logging.INFO,
    format="(%(process)d) [%(levelname).1s] - (%(asctime)s) - %(name)s >> %(message)s",
    datefmt="%m/%d %H:%M:%S",
)
_log = logging.getLogger("train")

wrappers = (RecordEpisodeStatistics,)

config = dict(
    env_name=None,
    time_limit=None,
    dummy_vecenv=False,
    seed=int(np.random.randint(2**31 - 1)),

    num_env_steps=100e6,

    eval_dir="./results/video/{id}",
    loss_dir="./results/loss/{id}",
    save_dir="./results/trained_models/{id}",
    model_id=None,

    log_interval=2000,
    save_interval=int(1e6),
    eval_interval=int(1e6),
    episodes_per_eval=8,
)


def _parse_args(args):
    # usage: python train.py rware1 seed=0 algorithm.lr=1e-3
    for arg in args:
        if "=" not in arg:
            with open(f"configs/{arg}.yaml") as f:
                config.update(yaml.safe_load(f))
            continue
        key, value = arg.split("=", 1)
        conf = config
        if key.startswith("algorithm."):
            conf, key = algorithm, key[len("algorithm."):]
        assert key in conf, f"Unknown config key '{key}'"
        try:
            conf[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            conf[key] = value


def _capture(fn, *args):
    # pass only the algorithm config entries that fn takes
    params = inspect.signature(fn).parameters
    return fn(*args, **{k: v for k, v in algorithm.items() if k in params})


def _squash_info(info):
    info = [i for i in info if i]
    new_info = {}
    keys = set([k for i in info for k in i.keys()])
    keys.discard("TimeLimit.truncated")
    keys.discard("terminal_observation")
    for key in keys:
        mean = np.mean([np.array(d[key]).sum() for d in info if key in d])
        new_info[key] = mean
    return new_info


def evaluate(
    seac,
    monitor_dir,
    episodes_per_eval,
    env_name,
    seed,
    dummy_vecenv,
    time_limit,
):
    device = algorithm["device"]

    eval_envs = make_vec_envs(
        env_name,
        seed,
        dummy_vecenv,
        episodes_per_eval,
        time_limit,
        wrappers,
        device,
        monitor_dir=monitor_dir,
    )

    n_obs = torch.stack(eval_envs.reset())

    all_infos = []

    while len(all_infos) < episodes_per_eval:
        _, n_action, _ = seac.model.act(n_obs)

        # Obser reward and next obs
        n_obs, _, done, infos = eval_envs.step(n_action)
        n_obs = torch.stack(n_obs)
        all_infos.extend([i for i in infos if "episode_reward" in i])

    eval_envs.close()
    info = _squash_info(all_infos)
    _log.info(
        f"Evaluation using {len(all_infos)} episodes: mean reward {info['episode_reward']:.5f}\n"
    )


def main(
    num_env_steps,
    env_name,
    seed,
    dummy_vecenv,
    time_limit,
    save_dir,
    eval_dir,
    loss_dir,
    model_id,
    log_interval,
    save_interval,
    eval_interval,
    episodes_per_eval,
):
    if model_id:
        run_id = f"{model_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    else:
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"

    torch.manual_seed(seed)
    np.random.seed(seed)

    if loss_dir:
        loss_dir = path.expanduser(loss_dir.format(id=run_id))
        utils.cleanup_log_dir(loss_dir)
        writer = SummaryWriter(loss_dir)
    else:
        writer = None

    eval_dir = path.expanduser(eval_dir.format(id=run_id))
    save_dir = path.expanduser(save_dir.format(id=run_id))

    utils.cleanup_log_dir(eval_dir)
    utils.cleanup_log_dir(save_dir)
    with open(path.join(save_dir, "config.yaml"), "w") as f:
        yaml.safe_dump({**config, "algorithm": algorithm}, f)

    torch.set_num_threads(1)
    envs = make_vec_envs(
        env_name,
        seed,
        dummy_vecenv,
        algorithm["num_processes"],
        time_limit,
        wrappers,
        algorithm["device"],
    )

    # all agents in one batched model; see batched.py
    seac = _capture(BatchedSEAC, envs.observation_space, envs.action_space)
    seac.storage.obs[0].copy_(torch.stack(envs.reset()))

    start = time.time()
    num_updates = (
        int(num_env_steps) // algorithm["num_steps"] // algorithm["num_processes"]
    )

    all_infos = deque(maxlen=10)

    progress = tqdm(
        range(1, num_updates + 1),
        desc=f"seed={seed}",
        unit="step",
        unit_scale=algorithm["num_steps"] * algorithm["num_processes"],
        mininterval=1,
    )
    with logging_redirect_tqdm():
        for j in progress:
            for step in range(algorithm["num_steps"]):
                # Sample actions for every agent at once: [N, P, 1]
                n_value, n_action, n_action_log_prob = seac.model.act(seac.storage.obs[step])

                # Obser reward and next obs
                obs, reward, done, infos = envs.step(n_action)

                # If done then clean the history of observations.
                masks = (1.0 - done).unsqueeze(1)

                bad_masks = torch.tensor(
                    [
                        [0.0] if info.get("TimeLimit.truncated", False) else [1.0]
                        for info in infos
                    ],
                    device=masks.device,
                )
                seac.storage.insert(
                    torch.stack(obs),
                    n_action,
                    n_action_log_prob,
                    n_value,
                    reward.t().unsqueeze(-1),  # [P, N] -> [N, P, 1]
                    masks,
                    bad_masks,
                )

                for info in infos:
                    if "episode_reward" in info:
                        all_infos.append(info)

            _capture(seac.compute_returns)
            loss = _capture(seac.update)
            seac.storage.after_update()

            if writer:
                for k, v in loss.items():
                    for agent_id, x in enumerate(v.tolist()):
                        writer.add_scalar(f"agent{agent_id}/{k}", x, j)

            if j % log_interval == 0 and len(all_infos) > 1:
                squashed = _squash_info(all_infos)

                total_num_steps = (
                    (j + 1) * algorithm["num_processes"] * algorithm["num_steps"]
                )
                end = time.time()
                _log.info(
                    f"Updates {j}, num timesteps {total_num_steps}, FPS {int(total_num_steps / (end - start))}"
                )
                _log.info(
                    f"Last {len(all_infos)} training episodes mean reward {squashed['episode_reward'].sum():.3f}"
                )

                for k, v in squashed.items():
                    if writer:
                        writer.add_scalar(k, v, j)
                all_infos.clear()

            if save_interval is not None and (
                j > 0 and j % save_interval == 0 or j == num_updates
            ):
                cur_save_dir = path.join(save_dir, f"u{j}")
                seac.save(cur_save_dir)  # batched.pt + per-agent agentX/models.pt
                shutil.make_archive(cur_save_dir, "xztar", save_dir, f"u{j}")
                shutil.rmtree(cur_save_dir)

            if eval_interval is not None and (
                j > 0 and j % eval_interval == 0 or j == num_updates
            ):
                evaluate(
                    seac,
                    os.path.join(eval_dir, f"u{j}"),
                    episodes_per_eval,
                    env_name,
                    seed,
                    dummy_vecenv,
                    time_limit,
                )
    envs.close()


if __name__ == "__main__":
    _parse_args(sys.argv[1:])
    main(**config)
