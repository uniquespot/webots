"""
train_simple.py

- Trains SAC on SimpleLandingEnv (JSON IPC)
- Obs: [dx, dy, altitude_z, visible]
- Action: [dx, dy, dz] normalized
- SAC tuned for stable continuous control
- Added: PeriodicSaveCallback + EvalCallback + TB-logging callback
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import (
    BaseCallback, CallbackList, EvalCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv
from datetime import datetime
import torch.nn as nn
import pickle
import os

from training.simple_env import SimpleLandingEnv

# =====================================================================
# 📌 DETAILED TENSORBOARD CALLBACK
# =====================================================================
class DetailedTBCallback(BaseCallback):
    """Log SAC internals: losses, entropy, gradients, action stats."""
    def __init__(self):
        super().__init__()

    def _on_step(self) -> bool:
        log = self.model.logger

        # Actor/Critic losses
        if "actor_loss" in log.name_to_value:
            log.record("loss/actor_loss", log.name_to_value["actor_loss"])
        if "critic_loss" in log.name_to_value:
            log.record("loss/critic_loss", log.name_to_value["critic_loss"])
        if "ent_coef" in log.name_to_value:
            log.record("loss/ent_coef", log.name_to_value["ent_coef"])

        # Gradient norms
        try:
            actor_norm = sum((p.grad.data.norm(2).item()
                              for p in self.model.actor.parameters()
                              if p.grad is not None))
            log.record("grad/actor_norm", actor_norm)
        except:
            pass

        try:
            critic_norm = sum((p.grad.data.norm(2).item()
                               for p in self.model.critic.parameters()
                               if p.grad is not None))
            log.record("grad/critic_norm", critic_norm)
        except:
            pass

        # Action distribution stats (log_std)
        try:
            std = self.model.actor.log_std.exp().mean().item()
            log.record("policy/action_std", std)
        except:
            pass

        return True


# =====================================================================
# 📌 PERIODIC MODEL CHECKPOINT CALLBACK
# =====================================================================
class PeriodicSaveCallback(BaseCallback):
    """
    Saves SAC model + replay buffer every N timesteps.
    Keeps only last X checkpoints.
    """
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
            model_path = self.save_path / fname

            try:
                self.model.save(str(model_path))
                if self.verbose:
                    print(f"[PeriodicSave] Saved model → {model_path}")
            except Exception as e:
                print("[PeriodicSave] ERROR:", e)

            # Optional replay buffer saving
            try:
                if hasattr(self.model, "replay_buffer"):
                    with open(str(model_path) + "_replay.pkl", "wb") as f:
                        pickle.dump(self.model.replay_buffer, f)
            except:
                pass

            # Track + prune older
            self._saved.append(model_path)
            if len(self._saved) > self.keep_last:
                old = self._saved.pop(0)
                try:
                    os.remove(str(old) + ".zip")
                except:
                    pass

        return True


# =====================================================================
# 🚀 MAIN TRAINING ENTRY
# =====================================================================
def main():
    print("=" * 70)
    print("🚁 SAC Training – JSON Landing Env")
    print("=" * 70)

    # Logging dirs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_root = Path("training/logs")
    tb_root  = Path("training/tb_logs")
    ckpt_dir = Path("training/checkpoints")
    best_dir = Path("training/best_model")

    for p in [log_root, tb_root, ckpt_dir, best_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------
    # ENVIRONMENT
    # ------------------------------------------
    env = SimpleLandingEnv()
    env = Monitor(env)

    # Eval env (should also match SimpleLandingEnv)
    eval_env = DummyVecEnv([lambda: Monitor(SimpleLandingEnv())])

    # ------------------------------------------
    # SAC MODEL
    # ------------------------------------------
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=5_000_000,
        learning_starts=5_000,
        batch_size=512,
        tau=0.005,
        gamma=0.98,
        train_freq=1,
        gradient_steps=2,
        use_sde=True,
        sde_sample_freq=32,
        ent_coef="auto",
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=nn.ReLU
        ),
        verbose=1,
        tensorboard_log=str(tb_root)
    )

    # TensorBoard + CSV
    new_logger = configure(str(tb_root / f"sac_json_{timestamp}"), ["tensorboard", "csv"])
    model.set_logger(new_logger)

    # ------------------------------------------
    # CALLBACKS
    # ------------------------------------------
    tb_cb    = DetailedTBCallback()
    save_cb  = PeriodicSaveCallback(save_freq=10_000, save_path=ckpt_dir, keep_last=10)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(log_root / f"eval_{timestamp}"),
        eval_freq=5_000,
        n_eval_episodes=3,
        deterministic=True
    )

    callback = CallbackList([tb_cb, save_cb, eval_cb])

    # ------------------------------------------
    # TRAIN
    # ------------------------------------------
    print("\n🎯 Starting SAC training...")
    print(f"TensorBoard: tensorboard --logdir {tb_root}")
    print(f"Checkpoints: {ckpt_dir}")
    print(f"Best model:  {best_dir}")
    print("-" * 70)

    total_timesteps = 20000_000

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=True
    )

    # SAVE FINAL
    final_path = log_root / f"sac_final_{timestamp}"
    model.save(str(final_path))
    print(f"\n✅ Training complete. Final model saved to: {final_path}")

    env.close()


if __name__ == "__main__":
    main()



####################################################
#working perfectly without checkpoining##########
############################################
# """
# train_simple.py

# - Trains SAC on SimpleLandingEnv (JSON IPC)
# - Obs: [dx, dy, altitude_z, visible]
# - Action: [dx, dy, dz] normalized
# - SAC tuned for stable continuous control
# """

# import sys
# from pathlib import Path

# sys.path.append(str(Path(__file__).parent.parent))

# import gymnasium as gym
# from stable_baselines3 import SAC
# from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.logger import configure
# from datetime import datetime
# import torch.nn as nn

# from training.simple_env import SimpleLandingEnv


# def main():
#     print("=" * 70)
#     print("🚁 SAC Training – JSON Landing Env")
#     print("=" * 70)

#     # Logs
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_root = Path("training/logs")
#     tb_root  = Path("training/tb_logs")
#     log_root.mkdir(parents=True, exist_ok=True)
#     tb_root.mkdir(parents=True, exist_ok=True)

#     run_log_dir = log_root / f"sac_json_{timestamp}"
#     run_tb_dir  = tb_root / f"sac_json_{timestamp}"
#     run_log_dir.mkdir(parents=True, exist_ok=True)

#     # Env
#     env = SimpleLandingEnv()
#     env = Monitor(env)  # adds 'episode' info to infos

#     # SAC with tuned hyperparams
#     model = SAC(
#         "MlpPolicy",
#         env,
#         learning_rate=1e-4,
#         buffer_size=5000000,
#         learning_starts=5_000,
#         batch_size=512,
#         tau=0.005,
#         gamma=0.98,
#         train_freq=1,
#         gradient_steps=2,
#         use_sde=True,
#         sde_sample_freq=32,
#         ent_coef="auto",
#         policy_kwargs=dict(
#             net_arch=[256, 256],
#             activation_fn=nn.ReLU
#         ),
#         verbose=1,
#         tensorboard_log=str(tb_root)
#     )

#     # Logger (TensorBoard + CSV)
#     new_logger = configure(str(run_tb_dir), ["tensorboard", "csv"])
#     model.set_logger(new_logger)

#     print("\n🎯 Starting SAC training...")
#     print(f"TensorBoard: tensorboard --logdir {tb_root}")
#     print(f"Logs dir:   {run_log_dir}")
#     print("-" * 70)

#     total_timesteps = 200_000

#     try:
#         model.learn(
#             total_timesteps=total_timesteps,
#             progress_bar=True
#         )
#     except KeyboardInterrupt:
#         print("\n⚠️ Training interrupted by user.")

#     # Save final model
#     model_path = run_log_dir / "sac_final_model"
#     model.save(str(model_path))
#     print(f"\n✅ Training complete. Model saved to: {model_path}")

#     env.close()


# if __name__ == "__main__":
#     main()









# """
# Advanced training script (JSON IPC version)
# - Uses SimpleLandingEnv (JSON-based)
# - Works with updated simple_controller JSON version
# - No pickle anywhere
# - Advanced logging, curriculum tracking, TensorBoard, CSV plots
# """

# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).parent.parent))

# from stable_baselines3 import SAC
# from stable_baselines3.common.callbacks import BaseCallback
# from stable_baselines3.common.logger import configure
# from training.simple_env import SimpleLandingEnv

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import json
# import os


# # ========== PLOTTING STYLE ==========
# sns.set_style("darkgrid")
# plt.rcParams['figure.figsize'] = (12, 8)



# # =====================================================================
# #  CALLBACK WITH ADVANCED LOGGING (UNCHANGED)
# # =====================================================================
# class AdvancedLoggingCallback(BaseCallback):
#     """Advanced callback with curriculum learning and extensive logging"""

#     def __init__(self, log_dir, verbose=1):
#         super().__init__(verbose)
#         self.log_dir = Path(log_dir)
#         self.log_dir.mkdir(parents=True, exist_ok=True)

#         # Episode-level log
#         self.episode_log = self.log_dir / "episodes.jsonl"

#         # Step-level log
#         self.step_log = self.log_dir / "steps.jsonl"

#         # Curriculum transitions
#         self.curriculum_log = self.log_dir / "curriculum.jsonl"

#         self.episode_rewards = []
#         self.episode_lengths = []
#         self.episode_successes = []
#         self.curriculum_transitions = []

#         self.current_stage = 0
#         self.episodes_in_stage = 0


#     # ---------------------------------------------------------
#     def _on_training_start(self):
#         print("\n" + "="*70)
#         print("📊 ADVANCED JSON LOGGING INITIALIZED")
#         print("="*70)
#         print(f"Episode log: {self.episode_log}")
#         print(f"Step log:    {self.step_log}")
#         print(f"Curriculum:  {self.curriculum_log}")
#         print("="*70 + "\n")


#     # ---------------------------------------------------------
#     def _on_step(self):
#         infos = self.locals.get("infos", [])

#         for info in infos:

#             # ------------------- STEP LOG -------------------
#             if "step_log" in info:
#                 for s in info["step_log"]:
#                     with open(self.step_log, "a") as f:
#                         f.write(json.dumps(s) + "\n")


#             # ---------------- EPISODE COMPLETE --------------
#             if "episode" in info:

#                 reward = info["episode"]["r"]
#                 length = info["episode"]["l"]

#                 success = float(info.get("success", 0.0))
#                 stage = info.get("stage", 0)
#                 stage_name = info.get("stage_name", "Unknown")
#                 term = info.get("termination_reason", "unknown")

#                 self.episode_rewards.append(reward)
#                 self.episode_lengths.append(length)
#                 self.episode_successes.append(success)
#                 self.episodes_in_stage += 1

#                 # 100-episode rolling stats
#                 mean_r100 = float(np.mean(self.episode_rewards[-100:]))
#                 sr100 = float(np.mean(self.episode_successes[-100:]))

#                 # Save JSON entry
#                 ep_data = {
#                     "episode": len(self.episode_rewards),
#                     "reward": reward,
#                     "length": length,
#                     "success": success,
#                     "stage": stage,
#                     "stage_name": stage_name,
#                     "mean_reward_100": mean_r100,
#                     "success_rate_100": sr100,
#                     "termination": term
#                 }
#                 with open(self.episode_log, "a") as f:
#                     f.write(json.dumps(ep_data) + "\n")

#                 # Stage changed?
#                 if stage != self.current_stage:
#                     prev = self.current_stage
#                     self.current_stage = stage

#                     entry = {
#                         "episode": len(self.episode_rewards),
#                         "old_stage": prev,
#                         "new_stage": stage,
#                         "stage_name": stage_name,
#                         "success_rate": sr100,
#                         "episodes_in_previous_stage": self.episodes_in_stage
#                     }
#                     self.curriculum_transitions.append(entry)

#                     with open(self.curriculum_log, "a") as f:
#                         f.write(json.dumps(entry) + "\n")

#                     self.episodes_in_stage = 0

#         return True


#     # ---------------------------------------------------------
#     def _on_training_end(self):
#         print("\n" + "="*70)
#         print("📊 TRAINING COMPLETE — SUMMARY WRITTEN")
#         print("="*70 + "\n")

#         summary = {
#             "total_episodes": len(self.episode_rewards),
#             "total_timesteps": self.num_timesteps,
#             "final_success_rate": float(np.mean(self.episode_successes[-100:])),
#             "final_mean_reward": float(np.mean(self.episode_rewards[-100:])),
#             "final_stage": int(self.current_stage),
#             "curriculum_transitions": len(self.curriculum_transitions)
#         }

#         with open(self.log_dir / "summary.json", "w") as f:
#             json.dump(summary, f, indent=2)

#         print(f"Summary saved → {self.log_dir / 'summary.json'}")



# # =====================================================================
# #  TRAINING MAIN()
# # =====================================================================
# def main():

#     print("="*70)
#     print("🚁 Vision-Based Landing Training (JSON IPC Version)")
#     print("="*70)
#     print("Algorithm: SAC")
#     print("Environment: SimpleLandingEnv (JSON)")
#     print("="*70 + "\n")

#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_dir = Path("training/logs") / f"json_{timestamp}"
#     tb_logs = Path("training/tb_logs")
#     log_dir.mkdir(parents=True, exist_ok=True)
#     tb_logs.mkdir(parents=True, exist_ok=True)

#     print("📡 Connecting to Webots controller (JSON)...")

#     env = SimpleLandingEnv()

#     # SB3 model
#     print("🧠 Initializing SAC...")
#     model = SAC(
#         "MlpPolicy",
#         env,
#         learning_rate=3e-4,
#         buffer_size=200_000,
#         learning_starts=1000,
#         batch_size=256,
#         tau=0.005,
#         gamma=0.99,
#         train_freq=1,
#         gradient_steps=1,
#         verbose=1,
#         tensorboard_log=str(tb_logs)
#     )

#     # SB3 logger
#     new_logger = configure(str(tb_logs / f"json_{timestamp}"), ["tensorboard", "csv"])
#     model.set_logger(new_logger)

#     callback = AdvancedLoggingCallback(log_dir)

#     print("\n🎯 Starting SAC training with JSON IPC...")
#     print(f"TensorBoard logs → {tb_logs}")
#     print("-"*70 + "\n")

#     try:
#         model.learn(
#             total_timesteps=100_000,
#             callback=callback,
#             progress_bar=True
#         )

#         model_path = log_dir / "final_model"
#         model.save(str(model_path))
#         print(f"\n✅ Model saved → {model_path}")

#     except KeyboardInterrupt:
#         print("\n⚠️ Training interrupted by user.")
#         model_path = log_dir / "interrupted_model"
#         model.save(str(model_path))
#         print(f"Partial model saved → {model_path}")

#     finally:
#         env.close()



# =====================================================================
# ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    main()




















# """
# Advanced training script with curriculum learning and extensive logging
# Logs every step, every episode, curriculum transitions, and generates detailed plots
# """
# import sys
# from pathlib import Path
# sys.path.append(str(Path(__file__).parent.parent))

# from stable_baselines3 import SAC
# from stable_baselines3.common.callbacks import BaseCallback
# from stable_baselines3.common.logger import configure
# from training.simple_env import SimpleLandingEnv
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import json

# # Set plotting style
# sns.set_style("darkgrid")
# plt.rcParams['figure.figsize'] = (12, 8)

# class AdvancedLoggingCallback(BaseCallback):
#     """Advanced callback with curriculum learning and extensive logging"""
    
#     def __init__(self, log_dir, verbose=1):
#         super().__init__(verbose)
#         self.log_dir = Path(log_dir)
#         self.log_dir.mkdir(parents=True, exist_ok=True)
        
#         # Episode-level logs
#         self.episode_log = self.log_dir / "episodes.csv"
#         self.episode_file = None
        
#         # Step-level logs (detailed)
#         self.step_log = self.log_dir / "steps_detailed.csv"
#         self.step_file = None
        
#         # Curriculum logs
#         self.curriculum_log = self.log_dir / "curriculum.csv"
#         self.curriculum_file = None
        
#         # Tracking
#         self.episode_rewards = []
#         self.episode_lengths = []
#         self.episode_successes = []
#         self.curriculum_transitions = []
        
#         # Step data accumulation
#         self.all_step_data = []
        
#         # Current curriculum stage
#         self.current_stage = 0
#         self.episodes_in_stage = 0
        
#     def _on_training_start(self):
#         # Initialize episode log
#         self.episode_file = open(self.episode_log, 'w', newline='')
#         self.episode_file.write('timestep,episode,stage,stage_name,reward,length,success,'
#                                'mean_reward_100,success_rate_100,pixel_error_mean,altitude_mean,'
#                                'termination_reason\n')
#         self.episode_file.flush()
        
#         # Initialize step log
#         self.step_file = open(self.step_log, 'w', newline='')
#         self.step_file.write('timestep,episode,step,stage,x,y,z,yaw,yaw_deg,'
#                             'dx,dy,pixel_error,horizontal_dist,marker_visible,marker_area,'
#                             'distance_to_marker,reward,done,success\n')
#         self.step_file.flush()
        
#         # Initialize curriculum log
#         self.curriculum_file = open(self.curriculum_log, 'w', newline='')
#         self.curriculum_file.write('timestep,episode,old_stage,new_stage,stage_name,'
#                                   'success_rate,episodes_in_stage,trigger_reason\n')
#         self.curriculum_file.flush()
        
#         print(f"\n{'='*70}")
#         print(f"📊 ADVANCED LOGGING INITIALIZED")
#         print(f"{'='*70}")
#         print(f"Episode log: {self.episode_log}")
#         print(f"Step log: {self.step_log}")
#         print(f"Curriculum log: {self.curriculum_log}")
#         print(f"{'='*70}\n")
    
#     def _on_step(self):
#         # Check for episode completions
#         infos = self.locals.get('infos', [])
        
#         for info in infos:
#             # Log step-level data if available
#             if 'step_log' in info:
#                 step_logs = info['step_log']
                
#                 for step_data in step_logs:
#                     # Write detailed step data
#                     self.step_file.write(
#                         f"{self.num_timesteps},{step_data['episode']},{step_data['step']},"
#                         f"{step_data['stage']},{step_data['x']:.4f},{step_data['y']:.4f},"
#                         f"{step_data['z']:.4f},{step_data['yaw']:.4f},{step_data['yaw_deg']:.2f},"
#                         f"{step_data['dx']:.4f},{step_data['dy']:.4f},"
#                         f"{step_data['pixel_error']:.4f},{step_data['horizontal_dist']:.4f},"
#                         f"{step_data['marker_visible']},{step_data['marker_area']:.2f},"
#                         f"{step_data['distance_to_marker']:.4f},{step_data['reward']:.4f},"
#                         f"{step_data['done']},{step_data['success']}\n"
#                     )
                    
#                     # Store for plotting
#                     self.all_step_data.append(step_data)
                
#                 self.step_file.flush()
            
#             # Episode completion
#             if 'episode' in info:
#                 ep_reward = info['episode']['r']
#                 ep_length = info['episode']['l']
#                 success = info.get('success', 0.0)
#                 stage = info.get('stage', 0)
#                 stage_name = info.get('stage_name', 'Unknown')
#                 termination_reason = info.get('termination_reason', 'unknown')
                
#                 self.episode_rewards.append(ep_reward)
#                 self.episode_lengths.append(ep_length)
#                 self.episode_successes.append(success)
#                 self.episodes_in_stage += 1
                
#                 # Calculate episode statistics
#                 if 'step_log' in info and len(info['step_log']) > 0:
#                     step_data = info['step_log']
#                     pixel_errors = [s['pixel_error'] for s in step_data]
#                     altitudes = [s['y'] for s in step_data]
#                     pixel_error_mean = np.mean(pixel_errors)
#                     altitude_mean = np.mean(altitudes)
#                 else:
#                     pixel_error_mean = 0.0
#                     altitude_mean = 0.0
                
#                 # Calculate metrics
#                 mean_reward_100 = np.mean(self.episode_rewards[-100:])
#                 success_rate_100 = np.mean(self.episode_successes[-100:])
                
#                 # Detect curriculum change
#                 if stage != self.current_stage:
#                     old_stage = self.current_stage
#                     self.current_stage = stage
                    
#                     # Log curriculum transition
#                     self.curriculum_file.write(
#                         f"{self.num_timesteps},{len(self.episode_rewards)},{old_stage},"
#                         f"{stage},\"{stage_name}\",{success_rate_100:.4f},"
#                         f"{self.episodes_in_stage},automatic\n"
#                     )
#                     self.curriculum_file.flush()
                    
#                     self.curriculum_transitions.append({
#                         'episode': len(self.episode_rewards),
#                         'old_stage': old_stage,
#                         'new_stage': stage,
#                         'success_rate': success_rate_100
#                     })
                    
#                     self.episodes_in_stage = 0
                    
#                     # Generate plots at curriculum transition
#                     self._generate_plots(milestone=f"stage_{stage}")
                
#                 # Write episode data
#                 self.episode_file.write(
#                     f"{self.num_timesteps},{len(self.episode_rewards)},{stage},"
#                     f"\"{stage_name}\",{ep_reward:.4f},{ep_length},{success},"
#                     f"{mean_reward_100:.4f},{success_rate_100:.4f},"
#                     f"{pixel_error_mean:.4f},{altitude_mean:.4f},\"{termination_reason}\"\n"
#                 )
#                 self.episode_file.flush()
                
#                 # Log to TensorBoard
#                 self.logger.record("episode/reward", ep_reward)
#                 self.logger.record("episode/length", ep_length)
#                 self.logger.record("episode/success", success)
#                 self.logger.record("episode/mean_reward_100", mean_reward_100)
#                 self.logger.record("episode/success_rate_100", success_rate_100)
#                 self.logger.record("episode/pixel_error_mean", pixel_error_mean)
#                 self.logger.record("episode/altitude_mean", altitude_mean)
#                 self.logger.record("curriculum/stage", stage)
#                 self.logger.record("curriculum/episodes_in_stage", self.episodes_in_stage)
                
#                 # Console output (every 5 episodes)
#                 if len(self.episode_rewards) % 5 == 0:
#                     print(f"[Stage {stage}] Episode {len(self.episode_rewards):4d} | "
#                           f"Reward: {ep_reward:7.2f} | "
#                           f"Success: {success:.0f} | "
#                           f"SR100: {success_rate_100:.1%} | "
#                           f"Length: {ep_length:3d} | "
#                           f"PixErr: {pixel_error_mean:.3f}")
                
#                 # Generate plots periodically
#                 if len(self.episode_rewards) % 100 == 0:
#                     self._generate_plots()
        
#         return True
    
#     def _generate_plots(self, milestone=None):
#         """Generate comprehensive plots"""
#         if len(self.episode_rewards) < 10:
#             return
        
#         print(f"\n📊 Generating plots... ", end='', flush=True)
        
#         plots_dir = self.log_dir / "plots"
#         plots_dir.mkdir(exist_ok=True)
        
#         suffix = f"_{milestone}" if milestone else ""
        
#         # 1. Training Progress Overview
#         fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
#         # Reward over time
#         ax = axes[0, 0]
#         ax.plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
#         if len(self.episode_rewards) >= 10:
#             rolling_mean = pd.Series(self.episode_rewards).rolling(window=50, min_periods=1).mean()
#             ax.plot(rolling_mean, linewidth=2, label='Rolling Mean (50)')
#         ax.set_xlabel('Episode')
#         ax.set_ylabel('Reward')
#         ax.set_title('Reward Progress')
#         ax.legend()
#         ax.grid(True, alpha=0.3)
        
#         # Success rate over time
#         ax = axes[0, 1]
#         success_rate = pd.Series(self.episode_successes).rolling(window=50, min_periods=1).mean()
#         ax.plot(success_rate, linewidth=2, color='green')
#         ax.axhline(y=0.8, color='r', linestyle='--', label='80% Target')
#         ax.set_xlabel('Episode')
#         ax.set_ylabel('Success Rate')
#         ax.set_title('Success Rate (Rolling 50)')
#         ax.set_ylim([0, 1])
#         ax.legend()
#         ax.grid(True, alpha=0.3)
        
#         # Episode length over time
#         ax = axes[1, 0]
#         ax.plot(self.episode_lengths, alpha=0.5)
#         if len(self.episode_lengths) >= 10:
#             rolling_mean = pd.Series(self.episode_lengths).rolling(window=50, min_periods=1).mean()
#             ax.plot(rolling_mean, linewidth=2, color='orange')
#         ax.set_xlabel('Episode')
#         ax.set_ylabel('Steps')
#         ax.set_title('Episode Length')
#         ax.grid(True, alpha=0.3)
        
#         # Curriculum stage over time
#         ax = axes[1, 1]
#         if len(self.all_step_data) > 0:
#             df = pd.DataFrame(self.all_step_data)
#             stage_per_episode = df.groupby('episode')['stage'].first()
#             ax.plot(stage_per_episode.index, stage_per_episode.values, linewidth=2, marker='o', markersize=3)
#             ax.set_xlabel('Episode')
#             ax.set_ylabel('Curriculum Stage')
#             ax.set_title('Curriculum Progression')
#             ax.set_yticks(range(6))
#             ax.grid(True, alpha=0.3)
        
#         plt.tight_layout()
#         plt.savefig(plots_dir / f"training_overview{suffix}.png", dpi=150, bbox_inches='tight')
#         plt.close()
        
#         # 2. Detailed Trajectory Analysis (last 100 episodes)
#         if len(self.all_step_data) > 0:
#             df = pd.DataFrame(self.all_step_data)
#             recent_episodes = df['episode'].unique()[-100:] if len(df['episode'].unique()) > 100 else df['episode'].unique()
#             df_recent = df[df['episode'].isin(recent_episodes)]
            
#             fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            
#             # Altitude over steps
#             ax = axes[0, 0]
#             for ep in recent_episodes[-10:]:  # Last 10 episodes
#                 ep_data = df_recent[df_recent['episode'] == ep]
#                 ax.plot(ep_data['step'], ep_data['y'], alpha=0.6, linewidth=1)
#             ax.set_xlabel('Step')
#             ax.set_ylabel('Altitude (m)')
#             ax.set_title('Altitude Trajectories (Last 10 Episodes)')
#             ax.grid(True, alpha=0.3)
            
#             # Pixel error over steps
#             ax = axes[0, 1]
#             for ep in recent_episodes[-10:]:
#                 ep_data = df_recent[df_recent['episode'] == ep]
#                 ax.plot(ep_data['step'], ep_data['pixel_error'], alpha=0.6, linewidth=1)
#             ax.axhline(y=0.05, color='r', linestyle='--', label='Success Threshold')
#             ax.set_xlabel('Step')
#             ax.set_ylabel('Pixel Error')
#             ax.set_title('Alignment Trajectories (Last 10 Episodes)')
#             ax.legend()
#             ax.grid(True, alpha=0.3)
            
#             # 2D position heatmap
#             ax = axes[0, 2]
#             scatter = ax.scatter(df_recent['x'], df_recent['z'], 
#                                c=df_recent['pixel_error'], cmap='RdYlGn_r', 
#                                alpha=0.3, s=10)
#             ax.scatter(0, 0, c='red', s=200, marker='*', label='Target', edgecolors='black', linewidths=2)
#             ax.set_xlabel('X Position (m)')
#             ax.set_ylabel('Z Position (m)')
#             ax.set_title('2D Position Heatmap (colored by pixel error)')
#             ax.legend()
#             ax.grid(True, alpha=0.3)
#             plt.colorbar(scatter, ax=ax, label='Pixel Error')
            
#             # Marker visibility over altitude
#             ax = axes[1, 0]
#             ax.scatter(df_recent['y'], df_recent['marker_visible'], alpha=0.1, s=5)
#             ax.set_xlabel('Altitude (m)')
#             ax.set_ylabel('Marker Visible')
#             ax.set_title('Marker Visibility vs Altitude')
#             ax.set_ylim([-0.1, 1.1])
#             ax.grid(True, alpha=0.3)
            
#             # Reward distribution by stage
#             ax = axes[1, 1]
#             df_recent.boxplot(column='reward', by='stage', ax=ax)
#             ax.set_xlabel('Stage')
#             ax.set_ylabel('Reward')
#             ax.set_title('Reward Distribution by Stage')
#             plt.suptitle('')  # Remove default title
#             ax.grid(True, alpha=0.3)
            
#             # Success rate by stage
#             ax = axes[1, 2]
#             success_by_stage = df_recent.groupby(['episode', 'stage'])['success'].max().reset_index()
#             stage_success = success_by_stage.groupby('stage')['success'].mean()
#             ax.bar(stage_success.index, stage_success.values, color='skyblue', edgecolor='black')
#             ax.set_xlabel('Stage')
#             ax.set_ylabel('Success Rate')
#             ax.set_title('Success Rate by Curriculum Stage')
#             ax.set_ylim([0, 1])
#             ax.grid(True, alpha=0.3, axis='y')
            
#             plt.tight_layout()
#             plt.savefig(plots_dir / f"trajectory_analysis{suffix}.png", dpi=150, bbox_inches='tight')
#             plt.close()
        
#         print("Done! ✓")
    
#     def _on_training_end(self):
#         print("\n" + "="*70)
#         print("📊 GENERATING FINAL COMPREHENSIVE PLOTS")
#         print("="*70 + "\n")
        
#         self._generate_plots(milestone="final")
        
#         # Generate summary statistics
#         summary = {
#             'total_episodes': len(self.episode_rewards),
#             'total_timesteps': self.num_timesteps,
#             'final_success_rate': float(np.mean(self.episode_successes[-100:])) if len(self.episode_successes) >= 100 else float(np.mean(self.episode_successes)),
#             'final_mean_reward': float(np.mean(self.episode_rewards[-100:])) if len(self.episode_rewards) >= 100 else float(np.mean(self.episode_rewards)),
#             'final_stage': int(self.current_stage),
#             'curriculum_transitions': len(self.curriculum_transitions),
#             'best_episode_reward': float(max(self.episode_rewards)) if self.episode_rewards else 0.0,
#         }
        
#         with open(self.log_dir / "summary.json", 'w') as f:
#             json.dump(summary, f, indent=2)
        
#         print(f"Summary saved to: {self.log_dir / 'summary.json'}")
        
#         if self.episode_file:
#             self.episode_file.close()
#         if self.step_file:
#             self.step_file.close()
#         if self.curriculum_file:
#             self.curriculum_file.close()

# def main():
#     print("="*70)
#     print("🚁 Advanced Vision-Based Landing with Curriculum Learning")
#     print("="*70)
#     print("Algorithm: SAC (Soft Actor-Critic)")
#     print("Environment: Simple box with camera")
#     print("Features: Curriculum learning + Extensive logging + Plots")
#     print("="*70)
#     print()
    
#     # Create log directories
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_dir = Path("training/logs") / f"advanced_{timestamp}"
#     tb_log_dir = Path("training/tb_logs")
#     log_dir.mkdir(parents=True, exist_ok=True)
#     tb_log_dir.mkdir(parents=True, exist_ok=True)
    
#     # Create environment
#     print("📡 Connecting to Webots...")
#     print("(Make sure Webots is running with simple_landing.wbt)")
#     print()
    
#     env = SimpleLandingEnv()
    
#     # Create SAC model
#     print("🧠 Initializing SAC model...")
#     model = SAC(
#         "MlpPolicy",
#         env,
#         learning_rate=3e-4,
#         buffer_size=200_000,
#         learning_starts=1000,
#         batch_size=256,
#         tau=0.005,
#         gamma=0.99,
#         train_freq=1,
#         gradient_steps=1,
#         verbose=1,
#         tensorboard_log=str(tb_log_dir)
#     )
    
#     # Setup logger
#     new_logger = configure(str(tb_log_dir / f"advanced_{timestamp}"), ["tensorboard", "csv"])
#     model.set_logger(new_logger)
    
#     # Create callback
#     callback = AdvancedLoggingCallback(log_dir=log_dir)
    
#     print("\n🎯 Starting curriculum training...")
#     print(f"TensorBoard: tensorboard --logdir {tb_log_dir}")
#     print(f"CSV logs: {log_dir}")
#     print(f"Plots: {log_dir / 'plots'}")
#     print("-"*70)
#     print()
    
#     try:
#         # Train
#         model.learn(
#             total_timesteps=100_000,  # Adjust as needed
#             callback=callback,
#             progress_bar=True
#         )
        
#         # Save model
#         model_path = log_dir / "final_model"
#         model.save(str(model_path))
#         print(f"\n✅ Training complete! Model saved to {model_path}")
        
#         # Print final stats
#         print(f"\n{'='*70}")
#         print(f"📊 FINAL STATISTICS")
#         print(f"{'='*70}")
#         print(f"Total Episodes: {len(callback.episode_rewards)}")
#         print(f"Final Stage: {callback.current_stage}/4")
#         print(f"Final Success Rate: {np.mean(callback.episode_successes[-100:]):.1%}")
#         print(f"Final Avg Reward: {np.mean(callback.episode_rewards[-100:]):.2f}")
#         print(f"Curriculum Transitions: {len(callback.curriculum_transitions)}")
#         print(f"{'='*70}\n")
        
#     except KeyboardInterrupt:
#         print("\n⚠️  Training interrupted")
#         model_path = log_dir / "interrupted_model"
#         model.save(str(model_path))
#         print(f"Model saved to {model_path}")
    
#     finally:
#         env.close()

# if __name__ == "__main__":
#     main()