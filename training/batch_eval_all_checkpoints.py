"""
Batch evaluate ALL SAC checkpoints in directory.

For each checkpoint:
  - Launch Webots
  - Run eval_webots_checkpoint.py
  - Gather results into combined_summary.csv
"""

import subprocess
from pathlib import Path
import pandas as pd
import argparse
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="training\checkpoints\sac_single_20251129_173453")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--out", default="batch_eval_results")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True, parents=True)

    ckpts = sorted(ckpt_dir.glob("*.zip"))
    rows = []

    for ckpt in ckpts:
        print("\n===================================================")
        print("Evaluating checkpoint:", ckpt)
        print("===================================================")

        eval_dir = out_dir / ckpt.stem
        eval_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "E:/webots_hrl_aruco_curriculum/.venv/Scripts/python.exe", "training/eval_webots_checkpoint.py",
            "--model", str(ckpt),
            "--episodes", str(args.episodes),
            "--output", str(eval_dir)
        ]
        subprocess.run(cmd)

        # Wait for filesystem sync
        time.sleep(1)

        # Read summary
        sum_csv = eval_dir / "summary.csv"
        if sum_csv.exists():
            df = pd.read_csv(sum_csv)
            df["checkpoint"] = ckpt.name
            rows.append(df.iloc[0])

    combined = pd.DataFrame(rows)
    combined.to_csv(out_dir / "combined_summary.csv", index=False)

    print("\nBatch evaluation complete.")
    print("Combined summary saved to:", out_dir / "combined_summary.csv")

if __name__ == "__main__":
    main()
