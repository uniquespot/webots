import subprocess
import os
import time
from pathlib import Path

def get_webots_executable():
    candidates = [
        r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe",
        r"C:\Program Files\Webots\webots.exe"
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    raise RuntimeError("Webots executable not found on system.")

def launch_webots_for_seed(seed: int, world_path: str):
    exe = get_webots_executable()

    env = os.environ.copy()
    env["PIPE_ID"] = str(seed)  # <-- THIS IS THE KEY

    cmd = [exe, world_path, "--no-rendering"]

    print(f"[Launcher] Starting Webots PID for seed {seed} using PIPE_ID={seed}")

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW
        if os.name == "nt" else 0
    )

    return proc

def launch_webots_for_seeds(seeds, world_path):
    procs = []
    for s in seeds:
        p = launch_webots_for_seed(s, world_path)
        procs.append(p)
        time.sleep(0.5)
    print(f"[Launcher] {len(procs)} Webots instances launched.")
    return procs


def kill_processes(processes):
    """
    Kill all Webots processes launched by this script.
    """
    print("[Launcher] Terminating Webots instances...")
    for p in processes:
        try:
            p.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    seeds = [0, 1, 2]
    procs = launch_webots_for_seeds(seeds, "worlds/alignment.wbt")
    input("Press Enter to terminate all instances...")
    kill_processes(procs)
