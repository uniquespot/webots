"""
Evaluate a SAC checkpoint in a fresh Webots instance.

This script:
  ✓ Launches Webots headless (or GUI)
  ✓ Creates a fresh SimpleLandingEnv (named pipes)
  ✓ Waits for Webots controller to connect
  ✓ Runs N evaluation episodes with deterministic policy
  ✓ Saves CSV summary + per-episode metrics
Usage:
    python eval_webots_checkpoint.py --model checkpoints/sac_50k.zip --episodes 20
"""

import argparse
from pathlib import Path
import time
import subprocess
import numpy as np
import pandas as pd
import torch

from stable_baselines3 import SAC
from simple_env import SimpleLandingEnv

# -----------------------
# Webots Launch Settings
# -----------------------
WEBOTS_PATH = r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"  # adjust for Windows
WORLD_FILE = r"E:\webots_hrl_aruco_curriculum\worlds\simple_landing.wbt"

# Linux example:
# WEBOTS_PATH = "/usr/local/webots/webots"
# WORLD_FILE = "/home/user/webots_hrl_aruco_curriculum/worlds/landing_world.wbt"

def launch_webots(headless=True):
    flags = ["--batch"] if headless else []
    print("[Eval] Launching Webots:", WEBOTS_PATH)
    return subprocess.Popen([WEBOTS_PATH, *flags, WORLD_FILE])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to SAC .zip checkpoint")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output", default="eval_results")
    parser.add_argument("--no-headless", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.output)
    out_dir.mkdir(exist_ok=True, parents=True)

    # 1) Launch Webots
    wb = launch_webots(headless=not args.no_headless)
    time.sleep(4)  # allow controller to initialize

    # 2) Load model
    print("[Eval] Loading model:", model_path)
    model = SAC.load(str(model_path), device="cpu")

    # 3) Create pipe-based env
    print("[Eval] Creating SimpleLandingEnv (waiting for Webots pipes)...")
    env = SimpleLandingEnv()

    # 4) Run evaluation episodes
    rewards, lengths, successes = [], [], []
    ep_details = []

    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        total_r = 0.0
        steps = 0
        success = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, truncated, info = env.step(action)
            total_r += float(r)
            steps += 1
            if "success" in info:
                success = bool(info["success"])

        rewards.append(total_r)
        lengths.append(steps)
        successes.append(int(success))

        print(f"[Eval] Episode {ep}: R={total_r:.2f}, steps={steps}, success={success}")
        ep_details.append({"episode": ep,
                           "reward": total_r,
                           "length": steps,
                           "success": int(success)})

    # 5) Summary
    summary = {
        "model": str(model_path),
        "episodes": args.episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
    }
    print("\n===== SUMMARY =====")
    for k, v in summary.items():
        print(k, ":", v)

    # 6) Save CSVs
    df_ep = pd.DataFrame(ep_details)
    df_ep.to_csv(out_dir / "episode_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)

    print("\n[Eval] Results written to:", out_dir)

    # 7) Cleanup
    env.close()
    wb.terminate()

if __name__ == "__main__":
    main()
