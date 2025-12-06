"""
run_all.py

Master pipeline runner:
1. Launch Webots instances (one per seed)
2. Run parallel training (SAC / PPO / TD3)
3. Kill Webots processes afterwards
"""

import argparse
from launch_webots_instances import launch_webots_for_seeds, kill_processes
from train_alignment_parallel import train_multiple_seeds_parallel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="sac",
                        choices=["sac", "ppo", "td3"],
                        help="RL algorithm to use")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[0, 1, 2, 3],
                        help="Seed list (also used as pipe_id)")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--world", type=str, default="worlds/alignment.wbt",
                        help="Path to Webots world file")
    args = parser.parse_args()

    seeds = args.seeds
    algo = args.algo.lower()
    ts = args.timesteps
    world = args.world

    print(f"\n=== 🚀 FULL PIPELINE START ===")
    print(f"Algo: {algo.upper()}")
    print(f"Seeds: {seeds}")
    print(f"Timesteps per seed: {ts:,}")
    print(f"World: {world}")
    print("================================\n")

    # Step 1 - Launch Webots
    print("Launching Webots instances...")
    procs = launch_webots_for_seeds(seeds, world_path=world)
    print("Waiting 3 seconds for Webots to load...")
    import time; time.sleep(3)

    # Step 2 - Train RL seeds in parallel
    print("\nStarting parallel RL training...\n")
    try:
        train_multiple_seeds_parallel(seeds, algo, ts)
    finally:
        # Step 3 - Cleanup Webots
        print("\nCleaning up Webots processes...")
        kill_processes(procs)

    print("\n=== 🎉 PIPELINE COMPLETE ===\n")


if __name__ == "__main__":
    main()
