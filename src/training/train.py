"""PPO training for OP3 locomotion.

    python -m src.training.train                     # uses config/training.yaml
    python -m src.training.train --timesteps 200000 --n-envs 4
    python -m src.training.train --resume src/training/checkpoints/op3_ppo_100000_steps.zip
"""
from __future__ import annotations

import argparse
import os

from ..motion.joint_control import PROJECT_ROOT, load_config


def make_env(cfg, rank, seed):
    def _f():
        from stable_baselines3.common.monitor import Monitor

        from .environment import OP3Env
        env = OP3Env(cfg)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int)
    ap.add_argument("--n-envs", type=int)
    ap.add_argument("--resume", type=str)
    ap.add_argument("--task", choices=["walk", "stand"])
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    cfg = load_config("training")
    if args.task:
        cfg["env"]["task"] = args.task
    p = cfg["ppo"]
    n_envs = args.n_envs or p["n_envs"]
    total = args.timesteps or p["total_timesteps"]
    ckpt_dir = os.path.join(PROJECT_ROOT, cfg["checkpoint"]["dir"])
    log_dir = os.path.join(PROJECT_ROOT, cfg["log_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    Vec = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    venv = Vec([make_env(cfg, i, p["seed"]) for i in range(n_envs)])
    stats_path = os.path.join(ckpt_dir, "vecnormalize.pkl")
    if args.resume and os.path.exists(stats_path):
        venv = VecNormalize.load(stats_path, venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    try:
        import tensorboard  # noqa: F401
        tb = log_dir
    except ImportError:
        tb = None

    if args.resume:
        model = PPO.load(args.resume, env=venv, tensorboard_log=tb)
    else:
        model = PPO(
            "MlpPolicy", venv, learning_rate=p["learning_rate"], n_steps=p["n_steps"],
            batch_size=p["batch_size"], n_epochs=p["n_epochs"], gamma=p["gamma"],
            gae_lambda=p["gae_lambda"], clip_range=p["clip_range"], ent_coef=p["ent_coef"],
            policy_kwargs=dict(net_arch=dict(pi=p["policy_net"], vf=p["policy_net"]),
                               log_std_init=p.get("log_std_init", -1.0)),
            tensorboard_log=tb, seed=p["seed"], verbose=1,
        )

    class SaveNorm(CheckpointCallback):
        def _on_step(self):
            ok = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                venv.save(stats_path)
            return ok

    cb = SaveNorm(save_freq=max(1, cfg["checkpoint"]["save_freq"] // n_envs),
                  save_path=ckpt_dir, name_prefix="op3_ppo")
    model.learn(total_timesteps=total, callback=cb, reset_num_timesteps=not args.resume)
    model.save(os.path.join(ckpt_dir, "op3_ppo_final"))
    venv.save(stats_path)
    venv.close()
    print("saved", os.path.join(ckpt_dir, "op3_ppo_final.zip"))


if __name__ == "__main__":
    main()
