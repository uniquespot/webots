"""
train_simple.py — FULL UPDATED

✔ SAC with gradient clipping
✔ EvalCallback for stable evaluation
✔ CheckpointCallback (periodic saving)
✔ Works with JSON Webots env
✔ TensorBoard logging
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList, BaseCallback
)

from training.simple_env import SimpleLandingEnv


# ---------------------- Gradient Clip Callback ----------------------
class GradClipCallback(BaseCallback):
    def __init__(self, max_norm=0.5, verbose=0):
        super().__init__(verbose)
        self.max_norm = max_norm

    def _on_step(self):
        for p in self.model.policy.parameters():
            if p.grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.policy.parameters(), self.max_norm
                )
        return True

class TensorboardStateCallback(BaseCallback):
    """
    Logs Webots state + reward component details to TensorBoard.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_reward = 0
        self.episode_length = 0

    def _on_step(self):
        info = self.locals.get("infos", [{}])[0]

        if "state" in info:
            s = info["state"]

            # --------------------------
            # 1. Log observations
            # --------------------------
            obs = s.get("obs", [0, 0, 0, 0])
            self.logger.record("obs/dx", float(obs[0]))
            self.logger.record("obs/dy", float(obs[1]))
            self.logger.record("obs/altitude", float(obs[2]))
            self.logger.record("obs/marker_visible", float(obs[3]))

            # --------------------------
            # 2. Log reward components
            # --------------------------
            rc = s.get("reward_components", {})
            for k, v in rc.items():
                self.logger.record(f"reward_components/{k}", float(v))

            # --------------------------
            # 3. Log extra fields
            # --------------------------
            self.logger.record("env/stage", float(s.get("stage", 0)))
            self.logger.record("env/success_flag", float(s.get("success", 0)))
            self.logger.record("env/marker_visible", float(s.get("marker_visible", 0)))
            self.logger.record("env/reward", float(s.get("reward", 0)))

        # Update episode stats
        self.episode_reward += float(info.get("reward", 0))
        self.episode_length += 1

        # --------------------------
        # End of Episode
        # --------------------------
        done = self.locals["dones"][0]
        if done:
            self.logger.record("episode/return", self.episode_reward)
            self.logger.record("episode/length", self.episode_length)

            # Reset episode stats
            self.episode_reward = 0
            self.episode_length = 0

        return True
# ---------------------- Eval Env Factory ----------------------------
def make_eval_env():
    env = SimpleLandingEnv()
    return Monitor(env)


# ------------------------------ MAIN --------------------------------
def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = Path("training/tb_logs") / f"sac_json_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)

    env = SimpleLandingEnv()
    env = Monitor(env)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=1_000_000,
        learning_starts=3000,
        batch_size=512,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        use_sde=True,
        sde_sample_freq=32,
        ent_coef="auto",
        device="auto",
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.ReLU
        ),
        verbose=1,
        tensorboard_log=str(log_dir)
    )

    # TB + CSV logger
    model.set_logger(configure(str(log_dir), ["tensorboard", "csv"]))

    # ------------------ Callbacks ------------------
    # eval_env = make_eval_env()

    eval_callback = []

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=str(log_dir / "checkpoints"),
        name_prefix="sac_step"
    )

    grad_clip_cb = GradClipCallback(max_norm=0.5)
    state_logger = TensorboardStateCallback()
    callbacks = CallbackList([
        checkpoint_callback,
        grad_clip_cb,state_logger
    ])

    print("\n🚁 Starting SAC training...")
    total_timesteps = 40000_000  # You can increase later to 1–2M

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        tb_log_name="sac_json"
    )

    model.save(str(log_dir / "final_sac_model"))
    print("✔ Training complete.")
    env.close()


if __name__ == "__main__":
    main()
