"""
train_alignment_seeded.py - Seeded training for alignment task

- Focus on marker alignment only (no landing)
- 2D action space (dx, dy)
- Single AlignmentEnv (NO DummyVecEnv / VecEnv) -> 1:1 with Webots pipes
- Multiple seed runs for reproducibility (like top RL papers)
- SAC with stable hyperparameters
- Detailed TensorBoard logging with reward components
- Periodic checkpoints
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import torch
import random
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import (
    BaseCallback, CallbackList
)
from datetime import datetime
import torch.nn as nn
import pickle
import os
import json

from simple_env_alignment import AlignmentEnv


# ============================================================
# SEED EVERYTHING
# ============================================================
def set_seed(seed: int):
    """Set seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make PyTorch deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"🌱 Seed set to {seed}")


# ============================================================
# CALLBACKS
# ============================================================
class DetailedTBCallback(BaseCallback):
    """Logs SAC internals: losses, ent_coef, grad norms, action std."""
    def __init__(self):
        super().__init__()

    def _on_step(self) -> bool:
        logger = self.model.logger
        nv = logger.name_to_value

        if "actor_loss" in nv:
            logger.record("loss/actor_loss", nv["actor_loss"])
        if "critic_loss" in nv:
            logger.record("loss/critic_loss", nv["critic_loss"])
        if "ent_coef" in nv:
            logger.record("loss/ent_coef", nv["ent_coef"])

        # Gradient norms
        try:
            actor_norm = sum(
                (p.grad.data.norm(2).item()
                 for p in self.model.actor.parameters()
                 if p.grad is not None)
            )
            logger.record("grad/actor_norm", actor_norm)
        except Exception:
            pass

        try:
            critic_norm = sum(
                (p.grad.data.norm(2).item()
                 for p in self.model.critic.parameters()
                 if p.grad is not None)
            )
            logger.record("grad/critic_norm", critic_norm)
        except Exception:
            pass

        # Action std (from log_std)
        try:
            std = self.model.actor.log_std.exp().mean().item()
            logger.record("policy/action_std", std)
        except Exception:
            pass

        return True


class PeriodicSaveCallback(BaseCallback):
    """Saves SAC model + replay buffer every save_freq steps."""
    def __init__(self, save_freq, save_path, keep_last=5,
                 name_prefix="sac_alignment", verbose=1):
        super().__init__(verbose)
        self.save_freq = int(save_freq)
        self.save_path = Path(save_path)
        self.keep_last = int(keep_last)
        self.name_prefix = name_prefix
        self.save_path.mkdir(parents=True, exist_ok=True)
        self._saved = []

    def _on_step(self) -> bool:
        if self.num_timesteps > 0 and self.num_timesteps % self.save_freq == 0:
            fname = f"{self.name_prefix}_{self.num_timesteps}"
            mpath = self.save_path / fname

            try:
                self.model.save(str(mpath))
                if self.verbose:
                    print(f"[PeriodicSave] Saved model → {mpath}")
            except Exception as e:
                print("[PeriodicSave] ERROR saving model:", e)

            # save replay buffer too
            try:
                if hasattr(self.model, "replay_buffer"):
                    with open(str(mpath) + "_replay.pkl", "wb") as f:
                        pickle.dump(self.model.replay_buffer, f)
            except Exception as e:
                print("[PeriodicSave] ERROR saving replay buffer:", e)

            self._saved.append(mpath)
            if len(self._saved) > self.keep_last:
                old = self._saved.pop(0)
                try:
                    os.remove(str(old) + ".zip")
                except Exception:
                    pass

        return True


class StatsCallback(BaseCallback):
    """
    Logs episode stats and reward components to TensorBoard:
    - env/episode_reward
    - env/episode_length
    - success/rate_50
    - curriculum/stage
    - reward/pixel, reward/horizontal, reward/bonus_visible, reward/bonus_aligned
    """
    def __init__(self, window: int = 50, verbose: int = 0):
        super().__init__(verbose)
        self.window = window
        self.success_hist = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if not infos:
            return True

        logger = self.model.logger

        # single env → infos is a list of length 1
        for info in infos:
            # Episode stats
            if "episode_reward" in info:
                logger.record("env/episode_reward", info["episode_reward"])
            if "episode_length" in info:
                logger.record("env/episode_length", info["episode_length"])

            # Success tracking
            if "success" in info and "episode_reward" in info:
                s_val = 1.0 if info["success"] else 0.0
                self.success_hist.append(s_val)
                if len(self.success_hist) > self.window:
                    self.success_hist = self.success_hist[-self.window:]
                sr = float(np.mean(self.success_hist)) if self.success_hist else 0.0
                logger.record(f"success/rate_{self.window}", sr)

            # Curriculum
            if "stage" in info:
                logger.record("curriculum/stage", info["stage"])

            # Reward components
            rc = info.get("reward_components", None)
            if rc:
                logger.record("reward/pixel",          float(rc.get("pixel", 0.0)))
                logger.record("reward/horizontal",     float(rc.get("horizontal", 0.0)))
                logger.record("reward/bonus_visible",  float(rc.get("bonus_visible", 0.0)))
                logger.record("reward/bonus_aligned",  float(rc.get("bonus_aligned", 0.0)))

        return True


# ============================================================
# TRAINING FUNCTION
# ============================================================
def train_with_seed(seed: int, total_timesteps: int = 1_000_000):
    """Train SAC model with specific seed."""
    print("=" * 80)
    print(f"🚁 SAC Alignment Training - SEED {seed}")
    print("=" * 80)

    # Set seed for reproducibility
    set_seed(seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_name = f"seed{seed}"

    log_root = Path("training/logs") / f"sac_alignment_{seed_name}_{timestamp}"
    tb_root  = Path("training/tb_logs") / f"sac_alignment_{seed_name}_{timestamp}"
    ckpt_dir = Path("training/checkpoints") / f"sac_alignment_{seed_name}_{timestamp}"

    for p in [log_root, tb_root, ckpt_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # Save seed info
    with open(log_root / "seed_info.json", "w") as f:
        json.dump({"seed": seed, "timestamp": timestamp}, f, indent=2)

    # ---------- Environment ----------
    # IMPORTANT: use a single raw AlignmentEnv, no DummyVecEnv / VecEnv.
    env = AlignmentEnv()
    # Optional: Monitor for additional episode stats
    # env = Monitor(env)

    # Seed the environment (SB3 will still also handle its own seeding)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    # ---------- SAC model (stable config for alignment) ----------
    model = SAC(
        "MlpPolicy",
        env,
        device="cuda" if torch.cuda.is_available() else "cpu",
        learning_rate=3e-5,
        buffer_size=1_000_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.995,        # slightly higher for alignment task
        train_freq=1,
        gradient_steps=1,
        use_sde=True,
        sde_sample_freq=4,
        ent_coef="auto",
        target_entropy="auto",
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.ReLU
        ),
        verbose=1,
        tensorboard_log=str(tb_root),
        seed=seed
    )

    # Logger (TensorBoard + CSV)
    logger = configure(str(tb_root), ["tensorboard", "csv"])
    model.set_logger(logger)

    tb_cb    = DetailedTBCallback()
    save_cb  = PeriodicSaveCallback(save_freq=50_000, save_path=ckpt_dir, keep_last=5)
    stats_cb = StatsCallback(window=50)

    callback = CallbackList([tb_cb, save_cb, stats_cb])

    print("\n🎯 Starting SAC training (Alignment task, 2D actions)...")
    print(f"Seed: {seed}")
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

    final_path = log_root / "sac_final_model"
    model.save(str(final_path))
    print(f"\n✅ Seed {seed} training complete. Final model saved to: {final_path}")

    env.close()

    return log_root, tb_root


# ============================================================
# MULTI-SEED TRAINING
# ============================================================
def train_multiple_seeds(seeds: list, total_timesteps: int = 1_000_000):
    """Train with multiple seeds sequentially."""
    print("\n" + "=" * 80)
    print("🔬 MULTI-SEED TRAINING FOR REPRODUCIBILITY")
    print(f"Seeds: {seeds}")
    print(f"Timesteps per seed: {total_timesteps:,}")
    print("=" * 80 + "\n")

    results = []

    for i, seed in enumerate(seeds, 1):
        print(f"\n{'#' * 80}")
        print(f"# Training {i}/{len(seeds)}: SEED {seed}")
        print(f"{'#' * 80}\n")

        log_root, tb_root = train_with_seed(seed, total_timesteps)
        results.append({
            "seed": seed,
            "log_root": str(log_root),
            "tb_root": str(tb_root)
        })

        print(f"\n✅ Completed seed {seed} ({i}/{len(seeds)})\n")

    # Save summary
    summary_path = Path("training/logs") / "multi_seed_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "seeds": seeds,
            "total_timesteps": total_timesteps,
            "results": results,
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)

    print("\n" + "=" * 80)
    print("🎉 ALL SEEDS COMPLETED!")
    print(f"Summary saved to: {summary_path}")
    print("\nTo compare runs in TensorBoard:")
    print("tensorboard --logdir training/tb_logs")
    print("=" * 80 + "\n")


# ============================================================
# MAIN
# ============================================================
def main():
    """Main entry point with seed configuration."""

    # Standard seeds used in RL papers
    SEEDS = [0, 1, 2, 3, 4]

    # Total timesteps per seed
    TIMESTEPS_PER_SEED = 3_000_000

    print("\n" + "=" * 80)
    print("🚁 ALIGNMENT-ONLY TRAINING WITH SEEDED RUNS")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  - Task: Marker alignment (no landing)")
    print(f"  - Action space: 2D (dx, dy)")
    print(f"  - Algorithm: SAC")
    print(f"  - Seeds: {SEEDS}")
    print(f"  - Timesteps per seed: {TIMESTEPS_PER_SEED:,}")
    print(f"  - Total training steps: {len(SEEDS) * TIMESTEPS_PER_SEED:,}")
    print("\n" + "=" * 80 + "\n")

    train_multiple_seeds(SEEDS, TIMESTEPS_PER_SEED)


if __name__ == "__main__":
    main()
