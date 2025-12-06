"""
Launch multiple Webots instances in fast mode
Each instance uses unique UDP ports for RL communication
"""
import os
import subprocess
import time
from pathlib import Path

# Configuration
NUM_ENVS = int(os.getenv("NUM_ENVS", "4"))
START_TX = int(os.getenv("START_TX", "61001"))
START_RX = int(os.getenv("START_RX", "62001"))

# Webots executable - Windows path
WEBOTS_BIN = os.getenv(
    "WEBOTS_BIN",
    r"C:\Program Files\Webots\msys64\mingw64\bin\webotsw.exe"
)

# World file
WORLD = "worlds/hrl_aruco_landing_fast.wbt"
PROJECT = Path(__file__).resolve().parents[1]
world_path = PROJECT / WORLD

if not world_path.exists():
    print(f"❌ ERROR: World file not found: {world_path}")
    print(f"Current directory: {os.getcwd()}")
    print(f"Project directory: {PROJECT}")
    exit(1)

print(f"🚀 Launching {NUM_ENVS} Webots fast-mode instances")
print(f"World: {world_path}")
print(f"Webots: {WEBOTS_BIN}")

procs = []
for i in range(NUM_ENVS):
    env = os.environ.copy()
    env["HRL_TX_PORT"] = str(START_TX + i)
    env["HRL_RX_PORT"] = str(START_RX + i)
    env["HRL_MAX_HEIGHT"] = os.getenv("HRL_MAX_HEIGHT", "50.0")
    env["HRL_MIN_HEIGHT"] = os.getenv("HRL_MIN_HEIGHT", "5.0")
    env["HRL_LATERAL_MAX"] = os.getenv("HRL_LATERAL_MAX", "8.0")
    env["HRL_SEED"] = str(3000 + i)
    
    # Unique Webots port per instance
    base_port = 1234 + i * 10
    
    cmd = [
        WEBOTS_BIN,
        f"--port={base_port}",
        "--no-rendering",
        "--stdout",
        "--stderr",
        "--batch",
        "--mode=fast",
        str(world_path.resolve())
    ]
    
    print(f"  [Env {i}] TX:{env['HRL_TX_PORT']} RX:{env['HRL_RX_PORT']} Port:{base_port}")
    
    p = subprocess.Popen(
        cmd,
        cwd=str(PROJECT),
        env=env,
        creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == 'nt' else 0
    )
    procs.append(p)
    time.sleep(1.0)  # Stagger launches

print(f"\n✅ All {NUM_ENVS} instances launched")
print("Press Ctrl+C to stop all instances")

try:
    while any(p.poll() is None for p in procs):
        time.sleep(1.0)
except KeyboardInterrupt:
    print("\n🛑 Stopping all Webots instances...")
    for p in procs:
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            p.kill()
    print("✅ All instances stopped")