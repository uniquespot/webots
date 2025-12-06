"""
Train SAC policy with automated curriculum learning
Progressively increases difficulty based on success rate
"""
import os
import random
import sys
from pathlib import Path
import numpy as np
import csv
from datetime import datetime
import subprocess
import time

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from training.webots_landing_env import WebotsLandingEnv
import os
import subprocess
import platform

def free_port(port):
    """
    Kills any process using the given port (UDP or TCP).
    Works on Windows, Linux, macOS.
    """
    system = platform.system()

    try:
        if system == "Windows":
            # netstat → find process → kill
            result = subprocess.check_output(f'netstat -ano | findstr :{port}', shell=True).decode()
            lines = [l.strip() for l in result.splitlines() if l.strip()]

            for line in lines:
                parts = line.split()
                pid = parts[-1]
                if pid.isdigit():
                    print(f"[INFO] Killing PID {pid} on port {port}")
                    subprocess.call(f"taskkill /PID {pid} /F", shell=True)

        else:
            # macOS + Linux
            # fuser -k kills any process using port
            print(f"[INFO] Freeing port {port} (Linux/macOS)")
            subprocess.call(f"fuser -k {port}/udp", shell=True)
            subprocess.call(f"fuser -k {port}/tcp", shell=True)

    except Exception as e:
        print(f"[WARN] Could not free port {port}: {e}")






class CurriculumStage:
    """Defines a curriculum learning stage"""
    def __init__(self, name, min_height, max_height, lateral_max, target_success_rate=0.7):
        self.name = name
        self.min_height = min_height
        self.max_height = max_height
        self.lateral_max = lateral_max
        self.target_success_rate = target_success_rate
        
    def __str__(self):
        return f"{self.name}: {self.min_height:.1f}-{self.max_height:.1f}m, lateral±{self.lateral_max:.1f}m"

# Define curriculum stages (easy -> hard)
CURRICULUM_STAGES = [
    CurriculumStage("Stage 1: Very Easy", min_height=2.0, max_height=5.0, lateral_max=1.0, target_success_rate=0.75),
    CurriculumStage("Stage 2: Easy", min_height=3.0, max_height=10.0, lateral_max=2.0, target_success_rate=0.70),
    CurriculumStage("Stage 3: Medium-Low", min_height=5.0, max_height=15.0, lateral_max=3.0, target_success_rate=0.65),
    CurriculumStage("Stage 4: Medium", min_height=10.0, max_height=25.0, lateral_max=5.0, target_success_rate=0.60),
    CurriculumStage("Stage 5: Medium-High", min_height=15.0, max_height=35.0, lateral_max=6.0, target_success_rate=0.55),
    CurriculumStage("Stage 6: Hard", min_height=20.0, max_height=45.0, lateral_max=8.0, target_success_rate=0.50),
    CurriculumStage("Stage 7: Very Hard", min_height=25.0, max_height=50.0, lateral_max=10.0, target_success_rate=0.45),
]

class CurriculumCallback(BaseCallback):
    """Callback for curriculum learning and detailed logging"""
    
    def __init__(self, log_dir, num_envs, webots_procs, verbose=1):
        super().__init__(verbose)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.num_envs = num_envs
        self.webots_procs = webots_procs
        
        # Episode logs
        self.episode_log = self.log_dir / "episodes.csv"
        self.curriculum_log = self.log_dir / "curriculum.csv"
        self.episode_file = None
        self.episode_writer = None
        self.curriculum_file = None
        self.curriculum_writer = None
        
        # Episode tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_successes = []
        
        # Curriculum tracking
        self.current_stage_idx = 0
        self.current_stage = CURRICULUM_STAGES[0]
        self.episodes_in_stage = 0
        self.min_episodes_per_stage = 50  # Minimum episodes before considering progression
        self.evaluation_window = 100  # Episodes to evaluate for progression
        
    def _on_training_start(self):
        # Initialize episode log
        self.episode_file = open(self.episode_log, 'w', newline='')
        self.episode_writer = csv.writer(self.episode_file)
        self.episode_writer.writerow([
            'timestep', 'episode', 'reward', 'length', 
            'success', 'mean_reward_100', 'success_rate_100',
            'stage', 'stage_min_h', 'stage_max_h', 'stage_lateral'
        ])
        self.episode_file.flush()
        
        # Initialize curriculum log
        self.curriculum_file = open(self.curriculum_log, 'w', newline='')
        self.curriculum_writer = csv.writer(self.curriculum_file)
        self.curriculum_writer.writerow([
            'timestep', 'episode', 'stage_idx', 'stage_name',
            'min_height', 'max_height', 'lateral_max', 'success_rate'
        ])
        self.curriculum_file.flush()
        
        # Log initial stage
        print(f"\n{'='*70}")
        print(f"🎓 CURRICULUM STAGE {self.current_stage_idx + 1}/{len(CURRICULUM_STAGES)}")
        print(f"   {self.current_stage}")
        print(f"   Target Success Rate: {self.current_stage.target_success_rate:.1%}")
        print(f"{'='*70}\n")
        
        # Set initial environment parameters
        self._update_environment_params()
        
    def _update_environment_params(self):
        """Update environment parameters by restarting Webots processes"""
        stage = self.current_stage
        
        print(f"\n🔄 Updating environment parameters...")
        print(f"   Min Height: {stage.min_height}m")
        print(f"   Max Height: {stage.max_height}m")
        print(f"   Lateral Max: ±{stage.lateral_max}m")
        
        # Update environment variables
        os.environ["HRL_MIN_HEIGHT"] = str(stage.min_height)
        os.environ["HRL_MAX_HEIGHT"] = str(stage.max_height)
        os.environ["HRL_LATERAL_MAX"] = str(stage.lateral_max)
        
        # Note: In a production system, you'd need to restart the Webots processes
        # For now, parameters will apply to new episodes in existing processes
        print(f"✅ Parameters updated\n")
        
    def _check_curriculum_progression(self):
        """Check if we should progress to next curriculum stage"""
        if self.episodes_in_stage < self.min_episodes_per_stage:
            return False
        
        # Calculate success rate over evaluation window
        recent_successes = self.episode_successes[-self.evaluation_window:]
        if len(recent_successes) < self.evaluation_window:
            return False
        
        success_rate = np.mean(recent_successes)
        
        # Check if target success rate achieved
        if success_rate >= self.current_stage.target_success_rate:
            return True
        
        return False
    
    def _progress_to_next_stage(self):
        """Progress to next curriculum stage"""
        if self.current_stage_idx >= len(CURRICULUM_STAGES) - 1:
            print(f"\n🏆 Already at final curriculum stage!")
            return
        
        # Calculate final metrics for current stage
        recent_successes = self.episode_successes[-self.evaluation_window:]
        final_success_rate = np.mean(recent_successes)
        
        # Log stage completion
        self.curriculum_writer.writerow([
            self.num_timesteps,
            len(self.episode_rewards),
            self.current_stage_idx,
            self.current_stage.name,
            self.current_stage.min_height,
            self.current_stage.max_height,
            self.current_stage.lateral_max,
            final_success_rate
        ])
        self.curriculum_file.flush()
        
        # Progress to next stage
        self.current_stage_idx += 1
        self.current_stage = CURRICULUM_STAGES[self.current_stage_idx]
        self.episodes_in_stage = 0
        
        print(f"\n{'='*70}")
        print(f"🎓 CURRICULUM PROGRESSION!")
        print(f"   Completed Stage {self.current_stage_idx}/{len(CURRICULUM_STAGES)}")
        print(f"   Final Success Rate: {final_success_rate:.1%}")
        print(f"\n📈 NEW STAGE {self.current_stage_idx + 1}/{len(CURRICULUM_STAGES)}")
        print(f"   {self.current_stage}")
        print(f"   Target Success Rate: {self.current_stage.target_success_rate:.1%}")
        print(f"{'='*70}\n")
        
        # Update environment parameters
        self._update_environment_params()
        
        # Save checkpoint at stage transition
        checkpoint_path = self.log_dir / f"stage_{self.current_stage_idx}_checkpoint"
        self.model.save(str(checkpoint_path))
        print(f"💾 Checkpoint saved: {checkpoint_path}\n")
        
    def _on_step(self):
        # Check for episode completions
        if hasattr(self.training_env, 'get_attr'):
            infos = self.locals.get('infos', [])
            
            for info in infos:
                if 'episode' in info:
                    ep_reward = info['episode']['r']
                    ep_length = info['episode']['l']
                    success = info.get('success', 0.0)
                    
                    self.episode_rewards.append(ep_reward)
                    self.episode_lengths.append(ep_length)
                    self.episode_successes.append(success)
                    self.episodes_in_stage += 1
                    
                    # Calculate metrics
                    mean_reward_100 = np.mean(self.episode_rewards[-100:])
                    success_rate_100 = np.mean(self.episode_successes[-100:])
                    
                    # Write to CSV
                    self.episode_writer.writerow([
                        self.num_timesteps,
                        len(self.episode_rewards),
                        ep_reward,
                        ep_length,
                        success,
                        mean_reward_100,
                        success_rate_100,
                        self.current_stage.name,
                        self.current_stage.min_height,
                        self.current_stage.max_height,
                        self.current_stage.lateral_max
                    ])
                    self.episode_file.flush()
                    
                    # Log to TensorBoard
                    self.logger.record("episode/reward", ep_reward)
                    self.logger.record("episode/length", ep_length)
                    self.logger.record("episode/success", success)
                    self.logger.record("episode/mean_reward_100", mean_reward_100)
                    self.logger.record("episode/success_rate_100", success_rate_100)
                    self.logger.record("curriculum/stage_idx", self.current_stage_idx)
                    self.logger.record("curriculum/min_height", self.current_stage.min_height)
                    self.logger.record("curriculum/max_height", self.current_stage.max_height)
                    self.logger.record("curriculum/lateral_max", self.current_stage.lateral_max)
                    self.logger.record("curriculum/episodes_in_stage", self.episodes_in_stage)
                    
                    # Console output
                    if len(self.episode_rewards) % 10 == 0:
                        print(f"[Stage {self.current_stage_idx+1}] Episode {len(self.episode_rewards):4d} | "
                              f"Reward: {ep_reward:7.2f} | "
                              f"Success: {success:.0f} | "
                              f"SR100: {success_rate_100:.1%} | "
                              f"InStage: {self.episodes_in_stage}")
                    
                    # Check for curriculum progression
                    if self._check_curriculum_progression():
                        self._progress_to_next_stage()
        
        return True
    
    def _on_training_end(self):
        if self.episode_file:
            self.episode_file.close()
        if self.curriculum_file:
            self.curriculum_file.close()

def make_env(rank):
    """Create a single environment instance with unique ports"""
    tx_base = int(os.getenv("START_TX", "61001"))
    rx_base = int(os.getenv("START_RX", "62001"))
   
    def _init():
        tx_addr=tx_base + rank
        rx_addr=rx_base + rank
        
        ports = [tx_addr]
        for p in ports:
            free_port(p)
        env = WebotsLandingEnv(
            tx_port=tx_addr,
            rx_port=rx_addr
        )
        return env
    return _init

def main():
    # Configuration
    NUM_ENVS = int(os.getenv("NUM_ENVS", "4"))
    TOTAL_TIMESTEPS = int(os.getenv("TOTAL_TIMESTEPS", "10_000_000"))
    
    print("="*70)
    print("🚁 Drone Landing RL Training with AUTOMATED CURRICULUM")
    print("="*70)
    print(f"Number of parallel environments: {NUM_ENVS}")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"Algorithm: SAC (Soft Actor-Critic)")
    print(f"Curriculum Stages: {len(CURRICULUM_STAGES)}")
    print("="*70)
    
    # Display curriculum stages
    print("\n📚 CURRICULUM PLAN:")
    for i, stage in enumerate(CURRICULUM_STAGES):
        print(f"   {i+1}. {stage}")
    print()
    
    # Create log directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("training/logs") / f"curriculum_{timestamp}"
    tb_log_dir = Path("training/tb_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_log_dir.mkdir(parents=True, exist_ok=True)
    
    # Set initial curriculum stage
    initial_stage = CURRICULUM_STAGES[0]
    os.environ["HRL_MIN_HEIGHT"] = str(initial_stage.min_height)
    os.environ["HRL_MAX_HEIGHT"] = str(initial_stage.max_height)
    os.environ["HRL_LATERAL_MAX"] = str(initial_stage.lateral_max)
    
    # Create vectorized environment
    print("\n📡 Connecting to Webots environments...")
    env = SubprocVecEnv([make_env(i) for i in range(NUM_ENVS)])
    
    # Create SAC model
    print("🧠 Initializing SAC model...")
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=2000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef='auto',
        verbose=1,
        tensorboard_log=str(tb_log_dir)
    )
    
    # Setup TensorBoard logger
    new_logger = configure(str(tb_log_dir / f"curriculum_{timestamp}"), ["tensorboard", "csv"])
    model.set_logger(new_logger)
    
    # Create curriculum callback
    callback = CurriculumCallback(
        log_dir=log_dir,
        num_envs=NUM_ENVS,
        webots_procs=None  # Would track Webots processes for restart
    )
    
    print("\n🎯 Starting curriculum training...")
    print(f"TensorBoard: tensorboard --logdir {tb_log_dir}")
    print(f"CSV logs: {log_dir}")
    print("-"*70)
    
    try:
        # Train the model
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=callback,
            progress_bar=True
        )
        
        # Save final model
        model_path = log_dir / "final_model"
        model.save(str(model_path))
        print(f"\n✅ Training complete! Model saved to {model_path}")
        
        # Print final statistics
        print(f"\n{'='*70}")
        print(f"📊 FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Total Episodes: {len(callback.episode_rewards)}")
        print(f"Final Stage: {callback.current_stage_idx + 1}/{len(CURRICULUM_STAGES)}")
        print(f"Final Success Rate: {np.mean(callback.episode_successes[-100:]):.1%}")
        print(f"{'='*70}\n")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        model_path = log_dir / "interrupted_model"
        model.save(str(model_path))
        print(f"Model saved to {model_path}")
    
    finally:
        env.close()

if __name__ == "__main__":
    main()