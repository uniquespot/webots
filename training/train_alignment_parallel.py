"""
train_alignment_parallel.py

- Runs multiple seeds in PARALLEL.
- Each seed uses its own Webots instance via unique pipe_id == seed.
- Algo selectable: SAC / PPO / TD3 (SAC recommended & tuned).
"""

import argparse
from pathlib import Path
from multiprocessing import Process
from datetime import datetime
import os
import json
import pickle

import numpy as np
import torch
import torch.nn as nn

from stable_baselines3 import SAC, PPO, TD3
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from simple_env_alignment import AlignmentEnv


# -------------------------------------------------------------------------
# SEEDING
# -------------------------------------------------------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"🌱 Seed set to {seed}")


# -------------------------------------------------------------------------
# CALLBACKS
# -------------------------------------------------------------------------
class DetailedTBCallback(BaseCallback):
    def _on_step(self) -> bool:
        logger = self.model.logger
        nv = logger.name_to_value

        # generic keys
        if "actor_loss" in nv:
            logger.record("loss/actor_loss", nv["actor_loss"])
        if "critic_loss" in nv:
            logger.record("loss/critic_loss", nv["critic_loss"])
        if "ent_coef" in nv:
            logger.record("loss/ent_coef", nv["ent_coef"])

        # grad norms for SAC / TD3
        try:
            if hasattr(self.model, "actor"):
                actor_norm = sum(
                    (p.grad.data.norm(2).item()
                     for p in self.model.actor.parameters()
                     if p.grad is not None)
                )
                logger.record("grad/actor_norm", actor_norm)
        except Exception:
            pass

        try:
            if hasattr(self.model, "critic"):
                critic_norm = sum(
                    (p.grad.data.norm(2).item()
                     for p in self.model.critic.parameters()
                     if p.grad is not None)
                )
                logger.record("grad/critic_norm", critic_norm)
        except Exception:
            pass

        # SAC action std
        try:
            if hasattr(self.model, "actor") and hasattr(self.model.actor, "log_std"):
                std = self.model.actor.log_std.exp().mean().item()
                logger.record("train/std", std)
        except Exception:
            pass

        return True


class PeriodicSaveCallback(BaseCallback):
    def __init__(self, save_freq, save_path, name_prefix="ckpt",
                 keep_last=5, verbose=1):
        super().__init__(verbose)
        self.save_freq = int(save_freq)
        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)
        self.name_prefix = name_prefix
        self.keep_last = int(keep_last)
        self.saved = []

    def _on_step(self) -> bool:
        if self.num_timesteps > 0 and self.num_timesteps % self.save_freq == 0:
            fname = f"{self.name_prefix}_{self.num_timesteps}"
            mpath = self.save_path / fname
            try:
                self.model.save(str(mpath))
                if self.verbose:
                    print(f"[PeriodicSave] Saved → {mpath}")
            except Exception as e:
                print("[PeriodicSave] save error:", e)

            # optional replay buffer save (for off-policy)
            try:
                if hasattr(self.model, "replay_buffer"):
                    with open(str(mpath) + "_replay.pkl", "wb") as f:
                        pickle.dump(self.model.replay_buffer, f)
            except Exception as e:
                print("[PeriodicSave] replay save error:", e)

            self.saved.append(mpath)
            if len(self.saved) > self.keep_last:
                old = self.saved.pop(0)
                try:
                    os.remove(str(old) + ".zip")
                except Exception:
                    pass

        return True


class StatsCallback(BaseCallback):
    def __init__(self, window=50, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.success_hist = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not infos:
            return True

        logger = self.model.logger

        for info in infos:
            if "episode_reward" in info:
                logger.record("env/episode_reward", info["episode_reward"])
            if "episode_length" in info:
                logger.record("env/episode_length", info["episode_length"])

            if "success" in info and "episode_reward" in info:
                s_val = 1.0 if info["success"] else 0.0
                self.success_hist.append(s_val)
                if len(self.success_hist) > self.window:
                    self.success_hist = self.success_hist[-self.window:]
                sr = float(np.mean(self.success_hist)) if self.success_hist else 0.0
                logger.record(f"success/rate_{self.window}", sr)

            if "stage" in info:
                logger.record("curriculum/stage", info["stage"])

            rc = info.get("reward_components", None)
            if rc:
                logger.record("reward/pixel",         float(rc.get("pixel", 0.0)))
                logger.record("reward/horizontal",    float(rc.get("horizontal", 0.0)))
                logger.record("reward/bonus_visible", float(rc.get("bonus_visible", 0.0)))
                logger.record("reward/bonus_aligned", float(rc.get("bonus_aligned", 0.0)))

        return True


# -------------------------------------------------------------------------
# MODEL FACTORY
# -------------------------------------------------------------------------
def make_model(algo: str, env, tb_root: Path, seed: int):
    algo = algo.lower()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    common_kwargs = dict(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        tensorboard_log=str(tb_root),
        seed=seed,
        device=device,
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.ReLU
        ),
    )

    if algo == "sac":
        return SAC(
            learning_rate=3e-5,
            buffer_size=1_000_000,
            learning_starts=5_000,
            batch_size=256,
            tau=0.005,
            gamma=0.995,
            train_freq=1,
            gradient_steps=1,
            use_sde=True,
            sde_sample_freq=4,
            ent_coef="auto",
            target_entropy="auto",     # stability
            **common_kwargs,
        )
    elif algo == "td3":
        return TD3(
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=5_000,
            batch_size=256,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            **common_kwargs,
        )
    elif algo == "ppo":
        return PPO(
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unknown algo '{algo}' (use sac / td3 / ppo)")


# -------------------------------------------------------------------------
# SINGLE-SEED TRAINING (RUN IN SEPARATE PROCESS)
# -------------------------------------------------------------------------
def train_one_seed(seed: int, algo: str, total_timesteps: int):
    print("=" * 80)
    print(f"🚁 {algo.upper()} Alignment Training - SEED {seed}")
    print("=" * 80)

    set_seed(seed)
    pipe_id = seed  # simple mapping

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_name = f"{algo}_seed{seed}"

    log_root = Path("training/logs") / f"{seed_name}_{timestamp}"
    tb_root  = Path("training/tb_logs") / f"{seed_name}_{timestamp}"
    ckpt_dir = Path("training/checkpoints") / f"{seed_name}_{timestamp}"

    for p in [log_root, tb_root, ckpt_dir]:
        p.mkdir(parents=True, exist_ok=True)

    with open(log_root / "seed_info.json", "w") as f:
        json.dump({"seed": seed, "algo": algo, "timestamp": timestamp}, f, indent=2)

    env = AlignmentEnv(pipe_id=pipe_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    model = make_model(algo, env, tb_root, seed)

    logger = configure(str(tb_root), ["tensorboard", "csv"])
    model.set_logger(logger)

    tb_cb    = DetailedTBCallback()
    save_cb  = PeriodicSaveCallback(save_freq=50_000, save_path=ckpt_dir,
                                    name_prefix=f"{algo}_seed{seed}")
    stats_cb = StatsCallback(window=50)

    callback = CallbackList([tb_cb, save_cb, stats_cb])

    print("\n🎯 Starting training...")
    print(f"Algo: {algo.upper()} | Seed: {seed} | Pipe ID: {pipe_id}")
    print(f"TensorBoard: tensorboard --logdir training/tb_logs")
    print(f"Checkpoints: {ckpt_dir}")
    print("-" * 80)

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user.")

    final_path = log_root / f"{algo}_final_model"
    model.save(str(final_path))
    print(f"\n✅ Seed {seed} training complete. Final model saved to: {final_path}")

    env.close()


# -------------------------------------------------------------------------
# PARALLEL MULTI-SEED TRAINING (USED BY run_all.py)
# -------------------------------------------------------------------------
def train_multiple_seeds_parallel(seeds, algo: str, total_timesteps: int):
    procs = []
    for s in seeds:
        p = Process(target=train_one_seed, args=(s, algo, total_timesteps))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


# -------------------------------------------------------------------------
# CLI ENTRY
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="sac",
                        choices=["sac", "ppo", "td3"])
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[0, 1, 2, 3])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print(f"🚁 PARALLEL ALIGNMENT TRAINING ({args.algo.upper()})")
    print("=" * 80)
    print(f"Seeds: {args.seeds}")
    print(f"Timesteps per seed: {args.timesteps:,}")
    print("=" * 80 + "\n")

    train_multiple_seeds_parallel(args.seeds, args.algo.lower(), args.timesteps)


if __name__ == "__main__":
    main()



# """
# train_alignment_parallel.py

# - Runs multiple seeds in PARALLEL
# - Each seed uses its own Webots instance via unique pipe_id
# - Algo selectable: SAC / PPO / TD3
# """

# import sys
# import argparse
# from pathlib import Path
# from multiprocessing import Process

# import numpy as np
# import torch
# import random
# import os
# import json
# from datetime import datetime
# import pickle
# import torch.nn as nn

# from stable_baselines3 import SAC, PPO, TD3
# from stable_baselines3.common.logger import configure
# from stable_baselines3.common.callbacks import BaseCallback, CallbackList

# from simple_env_alignment import AlignmentEnv


# # ============================================================
# # SEED EVERYTHING
# # ============================================================
# def set_seed(seed: int):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#     os.environ["PYTHONHASHSEED"] = str(seed)
#     print(f"🌱 Seed set to {seed}")


# # ============================================================
# # CALLBACKS (reused across algos)
# # ============================================================
# class DetailedTBCallback(BaseCallback):
#     """Logs internals when available (works best with SAC/TD3)."""
#     def __init__(self):
#         super().__init__()

#     def _on_step(self) -> bool:
#         logger = self.model.logger
#         nv = logger.name_to_value

#         # These keys may or may not exist depending on algo
#         for k_src, k_dst in [
#             ("actor_loss", "loss/actor_loss"),
#             ("critic_loss", "loss/critic_loss"),
#             ("ent_coef", "loss/ent_coef"),
#         ]:
#             if k_src in nv:
#                 logger.record(k_dst, nv[k_src])

#         # Try gradient norms generically (if attributes exist)
#         try:
#             # For SAC/TD3: model.actor / model.critic
#             actor_params = getattr(self.model, "actor", None)
#             critic_params = getattr(self.model, "critic", None)
#             if actor_params is not None:
#                 actor_norm = sum(
#                     (p.grad.data.norm(2).item()
#                      for p in actor_params.parameters()
#                      if p.grad is not None)
#                 )
#                 logger.record("grad/actor_norm", actor_norm)
#         except Exception:
#             pass

#         try:
#             critic_params = getattr(self.model, "critic", None)
#             if critic_params is not None:
#                 critic_norm = sum(
#                     (p.grad.data.norm(2).item()
#                      for p in critic_params.parameters()
#                      if p.grad is not None)
#                 )
#                 logger.record("grad/critic_norm", critic_norm)
#         except Exception:
#             pass

#         # Action std if available (SAC)
#         try:
#             if hasattr(self.model, "actor") and hasattr(self.model.actor, "log_std"):
#                 std = self.model.actor.log_std.exp().mean().item()
#                 logger.record("policy/action_std", std)
#         except Exception:
#             pass

#         return True


# class PeriodicSaveCallback(BaseCallback):
#     """Saves model + replay buffer (if any) every save_freq steps."""
#     def __init__(self, save_freq, save_path, keep_last=5, name_prefix="ckpt", verbose=1):
#         super().__init__(verbose)
#         self.save_freq = int(save_freq)
#         self.save_path = Path(save_path)
#         self.keep_last = int(keep_last)
#         self.name_prefix = name_prefix
#         self.save_path.mkdir(parents=True, exist_ok=True)
#         self._saved = []

#     def _on_step(self) -> bool:
#         if self.num_timesteps > 0 and self.num_timesteps % self.save_freq == 0:
#             fname = f"{self.name_prefix}_{self.num_timesteps}"
#             mpath = self.save_path / fname

#             try:
#                 self.model.save(str(mpath))
#                 if self.verbose:
#                     print(f"[PeriodicSave] Saved model → {mpath}")
#             except Exception as e:
#                 print("[PeriodicSave] ERROR saving model:", e)

#             # Save replay buffer if available (SAC/TD3)
#             try:
#                 if hasattr(self.model, "replay_buffer"):
#                     with open(str(mpath) + "_replay.pkl", "wb") as f:
#                         pickle.dump(self.model.replay_buffer, f)
#             except Exception as e:
#                 print("[PeriodicSave] ERROR saving replay buffer:", e)

#             self._saved.append(mpath)
#             if len(self._saved) > self.keep_last:
#                 old = self._saved.pop(0)
#                 try:
#                     os.remove(str(old) + ".zip")
#                 except Exception:
#                     pass

#         return True


# class StatsCallback(BaseCallback):
#     """
#     Logs episode stats and reward components to TensorBoard:
#     - env/episode_reward
#     - env/episode_length
#     - success/rate_50
#     - curriculum/stage
#     - reward/pixel, reward/horizontal, reward/bonus_visible, reward/bonus_aligned
#     """
#     def __init__(self, window: int = 50, verbose: int = 0):
#         super().__init__(verbose)
#         self.window = window
#         self.success_hist = []

#     def _on_step(self) -> bool:
#         infos = self.locals.get("infos", [])
#         if not infos:
#             return True

#         logger = self.model.logger

#         for info in infos:
#             if "episode_reward" in info:
#                 logger.record("env/episode_reward", info["episode_reward"])
#             if "episode_length" in info:
#                 logger.record("env/episode_length", info["episode_length"])

#             if "success" in info and "episode_reward" in info:
#                 s_val = 1.0 if info["success"] else 0.0
#                 self.success_hist.append(s_val)
#                 if len(self.success_hist) > self.window:
#                     self.success_hist = self.success_hist[-self.window:]
#                 sr = float(np.mean(self.success_hist)) if self.success_hist else 0.0
#                 logger.record(f"success/rate_{self.window}", sr)

#             if "stage" in info:
#                 logger.record("curriculum/stage", info["stage"])

#             rc = info.get("reward_components", None)
#             if rc:
#                 logger.record("reward/pixel",          float(rc.get("pixel", 0.0)))
#                 logger.record("reward/horizontal",     float(rc.get("horizontal", 0.0)))
#                 logger.record("reward/bonus_visible",  float(rc.get("bonus_visible", 0.0)))
#                 logger.record("reward/bonus_aligned",  float(rc.get("bonus_aligned", 0.0)))

#         return True


# # ============================================================
# # MODEL FACTORY
# # ============================================================
# def make_model(algo: str, env, tb_root: Path, seed: int):
#     algo = algo.lower()
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     common_kwargs = dict(
#         policy="MlpPolicy",
#         env=env,
#         verbose=1,
#         tensorboard_log=str(tb_root),
#         seed=seed,
#         device=device,
#         policy_kwargs=dict(
#             net_arch=[256, 256],
#             activation_fn=nn.ReLU
#         ),
#     )

#     if algo == "sac":
#         return SAC(
#             learning_rate=3e-5,
#             buffer_size=1_000_000,
#             learning_starts=5_000,
#             batch_size=256,
#             tau=0.005,
#             gamma=0.995,
#             train_freq=1,
#             gradient_steps=1,
#             use_sde=True,
#             sde_sample_freq=4,
#             ent_coef="auto",
#             target_entropy="auto",
#             **common_kwargs,
#         )
#     elif algo == "td3":
#         return TD3(
#             learning_rate=3e-4,
#             buffer_size=1_000_000,
#             learning_starts=5_000,
#             batch_size=256,
#             tau=0.005,
#             gamma=0.99,
#             train_freq=1,
#             gradient_steps=1,
#             policy_delay=2,
#             target_policy_noise=0.2,
#             target_noise_clip=0.5,
#             **common_kwargs,
#         )
#     elif algo == "ppo":
#         # PPO is on-policy; settings tuned for relatively slow env
#         return PPO(
#             learning_rate=3e-4,
#             n_steps=2048,
#             batch_size=64,
#             n_epochs=10,
#             gamma=0.99,
#             gae_lambda=0.95,
#             clip_range=0.2,
#             ent_coef=0.0,
#             vf_coef=0.5,
#             max_grad_norm=0.5,
#             **common_kwargs,
#         )
#     else:
#         raise ValueError(f"Unknown algo '{algo}'. Use sac / td3 / ppo")


# # ============================================================
# # SINGLE-SEED TRAINING (RUN IN ONE PROCESS)
# # ============================================================
# def train_one_seed(seed: int, algo: str, total_timesteps: int):
#     print("=" * 80)
#     print(f"🚁 {algo.upper()} Alignment Training - SEED {seed}")
#     print("=" * 80)

#     set_seed(seed)
#     pipe_id = seed  # simple mapping: seed → pipe_id

#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     seed_name = f"{algo}_seed{seed}"

#     log_root = Path("training/logs") / f"{seed_name}_{timestamp}"
#     tb_root  = Path("training/tb_logs") / f"{seed_name}_{timestamp}"
#     ckpt_dir = Path("training/checkpoints") / f"{seed_name}_{timestamp}"

#     for p in [log_root, tb_root, ckpt_dir]:
#         p.mkdir(parents=True, exist_ok=True)

#     with open(log_root / "seed_info.json", "w") as f:
#         json.dump({"seed": seed, "timestamp": timestamp, "algo": algo}, f, indent=2)

#     # Environment bound to pipe_id = seed
#     env = AlignmentEnv(pipe_id=pipe_id)

#     # SB3 will handle additional seeding
#     env.reset(seed=seed)
#     env.action_space.seed(seed)

#     model = make_model(algo, env, tb_root, seed)

#     logger = configure(str(tb_root), ["tensorboard", "csv"])
#     model.set_logger(logger)

#     tb_cb    = DetailedTBCallback()
#     save_cb  = PeriodicSaveCallback(save_freq=50_000, save_path=ckpt_dir,
#                                     keep_last=5, name_prefix=f"{algo}_seed{seed}")
#     stats_cb = StatsCallback(window=50)

#     callback = CallbackList([tb_cb, save_cb, stats_cb])

#     print("\n🎯 Starting training...")
#     print(f"Algo: {algo.upper()} | Seed: {seed} | Pipe ID: {pipe_id}")
#     print(f"TensorBoard: tensorboard --logdir training/tb_logs")
#     print(f"Checkpoints: {ckpt_dir}")
#     print("-" * 80)

#     try:
#         model.learn(
#             total_timesteps=total_timesteps,
#             callback=callback,
#             progress_bar=True
#         )
#     except KeyboardInterrupt:
#         print("\n⚠️ Training interrupted by user.")

#     final_path = log_root / f"{algo}_final_model"
#     model.save(str(final_path))
#     print(f"\n✅ Seed {seed} training complete. Final model saved to: {final_path}")

#     env.close()


# # ============================================================
# # PARALLEL MULTI-SEED TRAINING
# # ============================================================
# def train_multiple_seeds_parallel(seeds, algo: str, total_timesteps: int):
#     procs = []
#     for seed in seeds:
#         p = Process(target=train_one_seed, args=(seed, algo, total_timesteps))
#         p.start()
#         procs.append(p)

#     for p in procs:
#         p.join()


# # ============================================================
# # CLI ENTRY POINT
# # ============================================================
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--algo", type=str, default="sac",
#                         choices=["sac", "ppo", "td3"],
#                         help="RL algorithm to use")
#     parser.add_argument("--seeds", type=int, nargs="+",
#                         default=[0, 1, 2, 3],
#                         help="Seed list (also used as pipe_id)")
#     parser.add_argument("--timesteps", type=int, default=1_000_000,
#                         help="Timesteps per seed")
#     args = parser.parse_args()

#     algo = args.algo.lower()
#     seeds = args.seeds
#     total_timesteps = args.timesteps

#     print("\n" + "=" * 80)
#     print(f"🚁 PARALLEL ALIGNMENT TRAINING ({algo.upper()})")
#     print("=" * 80)
#     print(f"Seeds: {seeds}")
#     print(f"Timesteps per seed: {total_timesteps:,}")
#     print(f"Total effective timesteps: {len(seeds) * total_timesteps:,}")
#     print("=" * 80 + "\n")

#     # IMPORTANT: you must have one Webots instance per seed,
#     # launched with the matching PIPE_ID as controller argument.
#     #
#     # Example (Windows):
#     #   webots.exe worlds/alignment.wbt --args 0
#     #   webots.exe worlds/alignment.wbt --args 1
#     #   webots.exe worlds/alignment.wbt --args 2
#     #   webots.exe worlds/alignment.wbt --args 3
#     #
#     # Then run:
#     #   python train_alignment_parallel.py --algo sac --seeds 0 1 2 3

#     train_multiple_seeds_parallel(seeds, algo, total_timesteps)


# if __name__ == "__main__":
#     main()
