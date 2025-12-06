"""
train_simple.py  (Option A – single Webots, maximally stable)

- Single SimpleLandingEnv (no multi-Webots)
- SAC tuned for stability:
    lr=3e-5, batch=256, grad_steps=1, sde_sample_freq=4, gamma=0.99
- Detailed TensorBoard:
    * loss/actor_loss, loss/critic_loss, loss/ent_coef
    * grad/actor_norm, grad/critic_norm
    * policy/action_std
    * env/episode_reward, env/episode_length
    * success/rate_50
    * reward/pixel, reward/horizontal, reward/altitude,
      reward/bonus_visible, reward/bonus_success
    * curriculum/stage
- Periodic checkpoints
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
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

from training.simple_env import SimpleLandingEnv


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
    def __init__(self, save_freq, save_path, keep_last=5, name_prefix="sac_ckpt", verbose=1):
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

            # save replay buffer too (optional)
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
    - reward/pixel, reward/horizontal, reward/altitude,
      reward/bonus_visible, reward/bonus_success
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

        for info in infos:
            # Episode stats only appear on terminal steps (Monitor)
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

            # Reward components (for analysis)
            rc = info.get("reward_components", None)
            if rc:
                logger.record("reward/pixel",          float(rc.get("pixel", 0.0)))
                logger.record("reward/horizontal",     float(rc.get("horizontal", 0.0)))
                logger.record("reward/altitude",       float(rc.get("altitude", 0.0)))
                logger.record("reward/bonus_visible",  float(rc.get("bonus_visible", 0.0)))
                logger.record("reward/bonus_success",  float(rc.get("bonus_success", 0.0)))

        return True


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("🚁 SAC Training – Single Webots (Option A – maximally stable)")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_root = Path("training/logs") / f"sac_single_{timestamp}"
    tb_root  = Path("training/tb_logs") / f"sac_single_{timestamp}"
    ckpt_dir = Path("training/checkpoints") / f"sac_single_{timestamp}"

    for p in [log_root, tb_root, ckpt_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # ---------- Environment ----------
    env = SimpleLandingEnv()
    env = Monitor(env)

    # ---------- SAC model (stable config) ----------
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-5,
        buffer_size=1_000_000,
        learning_starts=3_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,     # important for stability
        use_sde=True,
        sde_sample_freq=4,    # more frequent SDE resampling → smoother exploration
        ent_coef="auto",
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.ReLU
        ),
        verbose=1,
        tensorboard_log=str(tb_root)
    )

    logger = configure(str(tb_root), ["tensorboard", "csv"])
    model.set_logger(logger)

    tb_cb    = DetailedTBCallback()
    save_cb  = PeriodicSaveCallback(save_freq=20_000, save_path=ckpt_dir, keep_last=5)
    stats_cb = StatsCallback(window=50)

    callback = CallbackList([tb_cb, save_cb, stats_cb])

    print("\n🎯 Starting SAC training (Option A – stable)...")
    print(f"TensorBoard: tensorboard --logdir training/tb_logs")
    print(f"Checkpoints: {ckpt_dir}")
    print("-" * 70)

    total_timesteps = 30000_000  # you can increase later if you want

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
    print(f"\n✅ Training complete. Final model saved to: {final_path}")

    env.close()


if __name__ == "__main__":
    main()
