"""
simple_env.py — Windows Named Pipes IPC
Python = SERVER
Webots = CLIENT

This version FIXES the issue of multiple JSON messages arriving
in one ReadFile by using a proper message buffer.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json
import time
import win32pipe, win32file, pywintypes

STATE_PIPE  = r"\\.\pipe\webots_state1"
ACTION_PIPE = r"\\.\pipe\webots_action1"


class SimpleLandingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        print("[Env] Creating named pipes (server)...")

        # Python creates the two pipes as SERVER
        self.state_pipe = win32pipe.CreateNamedPipe(
            STATE_PIPE,
            win32pipe.PIPE_ACCESS_INBOUND,
            win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_WAIT,
            1, 65536, 65536, 0, None
        )

        self.action_pipe = win32pipe.CreateNamedPipe(
            ACTION_PIPE,
            win32pipe.PIPE_ACCESS_OUTBOUND,
            win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_WAIT,
            1, 65536, 65536, 0, None
        )

        print("[Env] Waiting for Webots to connect to pipes...")
        win32pipe.ConnectNamedPipe(self.state_pipe, None)
        win32pipe.ConnectNamedPipe(self.action_pipe, None)
        print("[Env] Webots connected to named pipes.")

        # Handles
        self.state_in = self.state_pipe
        self.action_out = self.action_pipe

        # Internal buffer for partial JSON chunks
        self.recv_buffer = ""

        # Observation: [dx, dy, altitude, visible]
        self.observation_space = spaces.Box(
            low=np.array([-1,-1,0,0], dtype=np.float32),
            high=np.array([1,1,40,1], dtype=np.float32),
            dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-np.ones(3, np.float32),
            high=np.ones(3, np.float32),
            dtype=np.float32
        )

        self.current_obs = np.zeros(4, np.float32)
        self.state_version = -1
        self.episode_reward = 0.0
        self.episode_length = 0

        print("[Env] SimpleLandingEnv ready.")

    # ============================================================
    # PIPE READ WITH BUFFERING
    # ============================================================
    def _get_next_json_message(self):
        """
        Reads data from pipe, splits on newline, and returns
        exactly ONE complete JSON object each call.
        If buffer contains multiple messages, they are returned one-by-one.
        """

        # Try to extract a complete JSON msg from buffer
        if "\n" in self.recv_buffer:
            message, self.recv_buffer = self.recv_buffer.split("\n", 1)
            if message.strip():
                return json.loads(message)

        # Otherwise, read more data from pipe
        while True:
            try:
                _, data = win32file.ReadFile(self.state_in, 65536)
                chunk = data.decode(errors="ignore")
            except pywintypes.error as e:
                print("[Env] PIPE ERROR:", e)
                time.sleep(0.01)
                continue

            self.recv_buffer += chunk

            # Try extracting JSON messages
            if "\n" in self.recv_buffer:
                message, self.recv_buffer = self.recv_buffer.split("\n", 1)
                if message.strip():
                    return json.loads(message)

            # else continue reading until newline arrives

    # ============================================================
    # PIPE WRITE
    # ============================================================
    def _send_action(self, action):
        msg = json.dumps({"action": list(map(float, action))}) + "\n"
        win32file.WriteFile(self.action_out, msg.encode())

    # ============================================================
    # RESET
    # ============================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        print("[Env] Waiting for initial state from Webots...")

        data = self._get_next_json_message()

        self.state_version = int(data.get("state_version", 0))
        self.current_obs = np.array(data["obs"], dtype=np.float32)
        self.episode_reward = 0
        self.episode_length = 0

        print("[Env] Initial state:", self.current_obs)
        return self.current_obs, {}

    # ============================================================
    # STEP
    # ============================================================
    def step(self, action):
        # Send action to Webots
        self._send_action(action)

        # Wait for next unique state_version
        while True:
            data = self._get_next_json_message()
            if int(data.get("state_version", -1)) != self.state_version:
                new_state = data
                break

        self.state_version = int(new_state["state_version"])
        self.current_obs = np.array(new_state["obs"], np.float32)
        reward = float(new_state["reward"])
        done = bool(new_state["done"])
        success = bool(new_state["success"])

        self.episode_reward += reward
        self.episode_length += 1

        info = {
            "success": success,
            "stage": new_state.get("stage", 0),
            "stage_name": new_state.get("stage_name", ""),
            "termination_reason": new_state.get("termination_reason", "unknown"),
            "episode_reward": float(self.episode_reward),
            "episode_length": int(self.episode_length),
            "reward_components": new_state.get("reward_components", {})
        }

        if done:
            self.episode_reward = 0
            self.episode_length = 0

        return self.current_obs, reward, done, False, info

    # ============================================================
    def close(self):
        win32file.CloseHandle(self.state_in)
        win32file.CloseHandle(self.action_out)
        print("[Env] Closed.")



# """
# simple_env.py  (Option A – single Webots, maximally stable)

# - Single Webots instance
# - JSON IPC: webots_state.json / webots_action.json
# - Synchronized stepping via state_version
# - Observation: [dx, dy, altitude_z, visible]
# - Action: [dx, dy, dz] ∈ [-1, 1]
# - Exposes episode_reward, episode_length, success, stage & reward_components
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import json
# import time
# import os
# import shutil
# from pathlib import Path


# # -----------------------------------------------------------
# # JSON helpers
# # -----------------------------------------------------------
# def read_json(path: Path):
#     if not path.exists():
#         return None
#     for _ in range(8):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.005)
#         except Exception:
#             return None
#     return None


# def write_json(path: Path, data):
#     tmp = path.with_suffix(".tmp")
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     try:
#         if path.exists():
#             os.remove(path)
#     except Exception:
#         pass

#     for _ in range(10):
#         try:
#             shutil.copyfile(tmp, path)
#             break
#         except PermissionError:
#             time.sleep(0.005)


# # -----------------------------------------------------------
# # ENVIRONMENT
# # -----------------------------------------------------------
# class SimpleLandingEnv(gym.Env):
#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         # if os.name == "nt":
#         #     base = Path("C:/temp")
#         # else:
#         #     base = Path("/tmp")


#         if os.name == "nt":
#             # e.g. C:\Users\webots\AppData\Local\webots_ipc
#             base = Path(os.environ["LOCALAPPDATA"]) / "webots_ipc"
#         else:
#             # e.g. /tmp/webots_ipc
#             base = Path("/tmp") / "webots_ipc"


#         base.mkdir(exist_ok=True)

#         self.state_file  = base / "webots_state.json"
#         self.action_file = base / "webots_action.json"

#         # obs = [dx, dy, altitude_z, visible]
#         self.observation_space = spaces.Box(
#             low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
#             high=np.array([ 1.0,  1.0, 40.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         # action = [dx, dy, dz] normalized in [-1, 1]
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#             high=np.array([ 1.0,  1.0,  1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         self.current_obs   = np.zeros(4, dtype=np.float32)
#         self.state_version = -1

#         self.episode_reward = 0.0
#         self.episode_length = 0

#         # Clean old files
#         for p in [self.state_file, self.action_file]:
#             if p.exists():
#                 try:
#                     os.remove(p)
#                 except Exception:
#                     pass

#         print("[Env] SimpleLandingEnv initialized (single Webots, sync).")

#     # -------------------------------------------------------
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         print("[Env] Waiting for first Webots state...")

#         data = None
#         for _ in range(400):  # up to ~8s
#             data = read_json(self.state_file)
#             if data is not None:
#                 break
#             time.sleep(0.02)

#         self.episode_reward = 0.0
#         self.episode_length = 0

#         if data is None:
#             print("[Env] WARNING: no initial state, using zeros.")
#             self.current_obs = np.zeros(4, dtype=np.float32)
#             self.state_version = -1
#             return self.current_obs, {}

#         self.state_version = int(data.get("state_version", 0))
#         self.current_obs = np.array(data["obs"], dtype=np.float32)

#         return self.current_obs, {}

#     # -------------------------------------------------------
#     def step(self, action):
#         # send action to Webots
#         write_json(self.action_file, {"action": list(map(float, action))})

#         # wait for new state_version
#         t0 = time.time()
#         timeout = 3.0
#         new_state = None

#         while time.time() - t0 < timeout:
#             s = read_json(self.state_file)
#             if s is None:
#                 time.sleep(0.01)
#                 continue

#             v = int(s.get("state_version", -1))
#             if v != self.state_version:
#                 new_state = s
#                 break

#             time.sleep(0.005)

#         if new_state is None:
#             print("[Env] WARNING: state timeout")
#             return self.current_obs, -1.0, True, False, {"timeout": True}

#         self.state_version = int(new_state.get("state_version", self.state_version))
#         self.current_obs = np.array(new_state["obs"], dtype=np.float32)
#         reward = float(new_state["reward"])
#         done = bool(new_state["done"])
#         success = bool(new_state["success"])

#         self.episode_reward += reward
#         self.episode_length += 1

#         reward_components = new_state.get("reward_components", {})

#         info = {
#             "success": success,
#             "stage": new_state.get("stage", 0),
#             "stage_name": new_state.get("stage_name", ""),
#             "termination_reason": new_state.get("termination_reason", "unknown"),
#             "episode_reward": float(self.episode_reward),
#             "episode_length": int(self.episode_length),
#             "reward_components": reward_components,
#         }

#         if done:
#             # reset accumulators for next episode
#             self.episode_reward = 0.0
#             self.episode_length = 0

#         return self.current_obs, reward, done, False, info

#     # -------------------------------------------------------
#     def close(self):
#         for p in [self.state_file, self.action_file]:
#             if p.exists():
#                 try:
#                     os.remove(p)
#                 except Exception:
#                     pass
#         print("[Env] Closed SimpleLandingEnv.")


# # quick local smoke test (no Webots → will timeout)
# if __name__ == "__main__":
#     env = SimpleLandingEnv()
#     obs, info = env.reset()
#     print("Initial obs:", obs)
#     for i in range(3):
#         a = env.action_space.sample()
#         obs, r, d, tr, info = env.step(a)
#         print(f"step {i}: r={r}, done={d}, obs={obs}")
#         if d:
#             break
#     env.close()


# """
# simple_env.py
# - synchronized stepping with Webots
# - full JSON I/O
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import json
# import time
# import os
# import shutil
# from pathlib import Path


# # ============================================================
# # Paths
# # ============================================================
# BASE = Path("C:/temp") if os.name == "nt" else Path("/tmp")
# BASE.mkdir(exist_ok=True)

# STATE_FILE = BASE / "webots_state.json"
# ACTION_FILE = BASE / "webots_action.json"


# # ============================================================
# # JSON helpers
# # ============================================================
# def read_json(path: Path):
#     if not path.exists():
#         return None
#     for _ in range(6):
#         try:
#             with open(path, "r") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.005)
#         except:
#             return None
#     return None


# def write_json(path: Path, data):
#     tmp = path.with_suffix(".tmp")
#     with open(tmp, "w") as f:
#         json.dump(data, f)

#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     for _ in range(10):
#         try:
#             shutil.copyfile(tmp, path)
#             break
#         except PermissionError:
#             time.sleep(0.005)


# # ============================================================
# # ENVIRONMENT
# # ============================================================
# class SimpleLandingEnv(gym.Env):
#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         self.observation_space = spaces.Box(
#             low=np.array([-1, -1, 0, 0], dtype=np.float32),
#             high=np.array([1, 1, 40, 1], dtype=np.float32)
#         )

#         self.action_space = spaces.Box(
#             low=np.array([-1, -1, -1], dtype=np.float32),
#             high=np.array([1, 1, 1], dtype=np.float32)
#         )

#         self.state_version = -1
#         self.current_obs = np.zeros(4, dtype=np.float32)

#         # cleanup
#         for p in [STATE_FILE, ACTION_FILE]:
#             if p.exists():
#                 try: os.remove(p)
#                 except: pass

#         print("[Env] Ready (SYNC mode).")


#     # ========================================================
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         print("[Env] Waiting for Webots state...")

#         data = None
#         for _ in range(300):
#             data = read_json(STATE_FILE)
#             if data:
#                 break
#             time.sleep(0.02)

#         if data is None:
#             print("[Env] WARNING: no initial state. Using zeros.")
#             self.current_obs = np.zeros(4, np.float32)
#             return self.current_obs, {}

#         self.state_version = data["state_version"]
#         self.current_obs = np.array(data["obs"], np.float32)

#         return self.current_obs, {}


#     # ========================================================
#     def step(self, action):
#         # send action
#         write_json(ACTION_FILE, {"action": list(map(float, action))})

#         # wait for new state_version
#         start_v = self.state_version
#         new_state = None

#         t0 = time.time()
#         while time.time() - t0 < 2.0:
#             s = read_json(STATE_FILE)
#             if s and s["state_version"] != start_v:
#                 new_state = s
#                 break
#             time.sleep(0.005)

#         if new_state is None:
#             return self.current_obs, -1.0, True, False, {"timeout": True}

#         self.state_version = new_state["state_version"]
#         self.current_obs = np.array(new_state["obs"], np.float32)
#         reward = float(new_state["reward"])
#         done = bool(new_state["done"])
#         success = bool(new_state["success"])

#         info = {
#             "success": success,
#             "stage": new_state["stage"],
#             "stage_name": new_state["stage_name"],
#             "termination_reason": new_state["termination_reason"]
#         }

#         return self.current_obs, reward, done, False, info


#     # ========================================================
#     def close(self):
#         for p in [STATE_FILE, ACTION_FILE]:
#             if p.exists():
#                 try: os.remove(p)
#                 except: pass
#         print("[Env] Closed.")

## workin gjust file but not sync with webots i think 
# """
# simple_env.py

# Gymnasium environment for Webots RL:
# - JSON IPC (no pickle)
# - Observation: [dx, dy, altitude_z, visible]
# - Action: [dx, dy, dz] normalized in [-1, 1]
# - Windows-safe I/O (no os.replace)
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import json
# import time
# import os
# from pathlib import Path
# import shutil

# # -----------------------------------------------------------
# # FILES (Windows-safe)
# # -----------------------------------------------------------
# BASE = Path("C:/temp") if os.name == "nt" else Path("/tmp")
# BASE.mkdir(exist_ok=True)

# STATE_FILE  = BASE / "webots_state.json"
# ACTION_FILE = BASE / "webots_action.json"


# # -----------------------------------------------------------
# # SAFE JSON READ/WRITE
# # -----------------------------------------------------------
# def read_json(path: Path):
#     """Read JSON safely, tolerant to partial writes."""
#     if not path.exists():
#         return None
#     for _ in range(8):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.01)
#         except Exception:
#             return None
#     return None


# def write_json(path: Path, data):
#     """Write JSON using tmp + copy (no os.replace)."""
#     tmp = path.with_suffix(".tmp")
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     for _ in range(10):
#         try:
#             shutil.copyfile(tmp, path)
#             break
#         except PermissionError:
#             time.sleep(0.01)


# # -----------------------------------------------------------
# # ENVIRONMENT
# # -----------------------------------------------------------
# class SimpleLandingEnv(gym.Env):
#     """JSON-based landing env with low-dimensional obs."""

#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         # obs = [dx, dy, altitude_z, visible_flag]
#         self.observation_space = spaces.Box(
#             low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
#             high=np.array([ 1.0,  1.0, 40.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         # action = [dx, dy, dz] normalized
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#             high=np.array([ 1.0,  1.0,  1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         self.current_obs = np.zeros(4, dtype=np.float32)
#         self.episode_count = 0

#         # Clean old files
#         for p in (STATE_FILE, ACTION_FILE):
#             try:
#                 if p.exists():
#                     os.remove(p)
#             except:
#                 pass

#         print("[Env] JSON SimpleLandingEnv initialized.")

#     # -------------------------------------------------------
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         print("[Env] Waiting for first Webots state...")

#         data = None
#         # Wait up to 10s for first state
#         for _ in range(200):
#             data = read_json(STATE_FILE)
#             if data is not None:
#                 break
#             time.sleep(0.05)

#         if data is None:
#             print("[Env] WARNING: No initial state received, using zeros.")
#             self.current_obs = np.zeros(4, dtype=np.float32)
#             return self.current_obs, {}

#         self.current_obs = np.array(data["obs"], dtype=np.float32)
#         self.episode_count += 1

#         return self.current_obs, {}

#     # -------------------------------------------------------
#     def step(self, action):
#         # Write action for controller
#         write_json(ACTION_FILE, {"action": list(map(float, action))})

#         # Wait for new state (up to 2 seconds)
#         state = None
#         t0 = time.time()
#         while time.time() - t0 < 2.0:
#             state = read_json(STATE_FILE)
#             if state is not None:
#                 break
#             time.sleep(0.01)

#         if state is None:
#             print("[Env] WARNING: state timeout, terminating episode.")
#             return self.current_obs, -1.0, True, False, {"timeout": True}

#         self.current_obs = np.array(state["obs"], dtype=np.float32)
#         reward = float(state["reward"])
#         done = bool(state["done"])
#         success = bool(state["success"])

#         info = {
#             "success": success,
#             "stage": state.get("stage", 0),
#             "stage_name": state.get("stage_name", ""),
#             "termination_reason": state.get("termination_reason", "unknown")
#         }

#         return self.current_obs, reward, done, False, info

#     # -------------------------------------------------------
#     def close(self):
#         for p in (STATE_FILE, ACTION_FILE):
#             try:
#                 if p.exists():
#                     os.remove(p)
#             except:
#                 pass
#         print("[Env] Closed SimpleLandingEnv.")


# # Local quick test
# if __name__ == "__main__":
#     env = SimpleLandingEnv()
#     obs, info = env.reset()
#     print("Initial obs:", obs)
#     for i in range(5):
#         a = env.action_space.sample()
#         obs, r, d, tr, info = env.step(a)
#         print(f"step {i}: r={r}, done={d}, obs={obs}")
#         if d:
#             break
#     env.close()



# ############################################################
# # Simple Webots Gymnasium Environment with JSON Communication
# #working perfectly
# ############################################################
# """
# Simple JSON-based Gymnasium environment for Webots RL training.
# - NO pickle (Windows-safe)
# - No replace() or rename() conflicts
# - Safe JSON reads even during writing
# - Works with new simple_controller JSON output
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import json
# import time
# import os
# from pathlib import Path

# # -----------------------------------------------------------
# # FILES (Windows-safe)
# # -----------------------------------------------------------
# BASE = Path("C:/temp") if os.name == "nt" else Path("/tmp")
# BASE.mkdir(exist_ok=True)

# STATE_FILE = BASE / "webots_state.json"
# ACTION_FILE = BASE / "webots_action.json"


# # -----------------------------------------------------------
# # SAFE JSON READ
# # -----------------------------------------------------------
# def read_json(path: Path):
#     """Read JSON file safely during concurrent writes."""
#     if not path.exists():
#         return None

#     for _ in range(6):  # retry loop
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.01)
#         except Exception:
#             return None
#     return None


# # -----------------------------------------------------------
# # SAFE JSON WRITE
# # -----------------------------------------------------------
# def write_json(path: Path, data):
#     """Write JSON safely without replacing open file."""
#     tmp = path.with_suffix(".tmp")

#     # 1. Write to tmp file
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     # 2. Try remove old file
#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     # 3. Copy tmp → final (Windows-safe)
#     import shutil
#     for _ in range(5):
#         try:
#             shutil.copyfile(tmp, path)
#             break
#         except PermissionError:
#             time.sleep(0.01)


# # -----------------------------------------------------------
# # ENVIRONMENT CLASS
# # -----------------------------------------------------------
# class SimpleLandingEnv(gym.Env):
#     """JSON-based RL environment for Webots drone landing."""

#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         # Observation: [dx, dy, altitude, visible]
#         self.observation_space = spaces.Box(
#             low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 40.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         # Action: [dx, dy, dz] (normalized)
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         self.current_obs = None
#         self.episode_count = 0

#         # Clean old files
#         if STATE_FILE.exists():
#             try: os.remove(STATE_FILE)
#             except: pass
#         if ACTION_FILE.exists():
#             try: os.remove(ACTION_FILE)
#             except: pass

#         print("[Env] JSON environment initialized.")

#     # -----------------------------------------------------------
#     # RESET
#     # -----------------------------------------------------------
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         print("[Env] Waiting for Webots to create first JSON state...")

#         # Wait for initial state
#         for _ in range(200):  # 200 × 50ms = 10s
#             data = read_json(STATE_FILE)
#             if data is not None:
#                 break
#             time.sleep(0.05)

#         if data is None:
#             print("[Env] WARNING: No state received.")
#             return np.zeros(4, dtype=np.float32), {}

#         self.current_obs = np.array(data["obs"], dtype=np.float32)
#         self.episode_count += 1

#         return self.current_obs, {}

#     # -----------------------------------------------------------
#     # STEP
#     # -----------------------------------------------------------
#     def step(self, action):
#         # Send action to Webots
#         write_json(ACTION_FILE, {"action": list(map(float, action))})

#         # Wait for new state
#         state = None
#         t0 = time.time()
#         while time.time() - t0 < 2.0:
#             state = read_json(STATE_FILE)
#             if state is not None:
#                 break
#             time.sleep(0.01)

#         if state is None:
#             # Timeout: keep last obs
#             return (
#                 self.current_obs,
#                 -1.0,
#                 True,
#                 False,
#                 {"timeout": True}
#             )

#         # Extract RL data
#         self.current_obs = np.array(state["obs"], dtype=np.float32)
#         reward = float(state["reward"])
#         done = bool(state["done"])
#         success = bool(state["success"])

#         info = {
#             "success": success,
#             "stage": state.get("stage", 0),
#             "stage_name": state.get("stage_name", ""),
#             "termination_reason": state.get("termination_reason", "unknown")
#         }

#         return self.current_obs, reward, done, False, info

#     # -----------------------------------------------------------
#     # CLOSE
#     # -----------------------------------------------------------
#     def close(self):
#         try:
#             if ACTION_FILE.exists():
#                 os.remove(ACTION_FILE)
#             if STATE_FILE.exists():
#                 os.remove(STATE_FILE)
#         except:
#             pass

#         print("[Env] Closed cleanly.")


# # -----------------------------------------------------------
# # LOCAL TEST
# # -----------------------------------------------------------
# if __name__ == "__main__":
#     env = SimpleLandingEnv()
#     obs, info = env.reset()
#     print("Initial observation:", obs)

#     for i in range(5):
#         action = env.action_space.sample()
#         obs, reward, done, trunc, info = env.step(action)
#         print(f"Step {i}: reward={reward}, done={done}, obs={obs}")

#     env.close()
















# """
# Simple Gymnasium environment using file-based communication
# Robust on Windows (no WinError 32) with atomic writes and safe reads.

# - Communicates with Webots via two pickle files:
#   STATE_FILE: state dict from controller (small)
#   ACTION_FILE: action array from RL
# - Detailed per-step logging is done directly in Webots to a CSV file,
#   NOT passed through pickle.
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import pickle
# import time
# from pathlib import Path
# import os
# import uuid

# # Cross-platform temporary folder
# if os.name == "nt":
#     TMP_DIR = Path("C:/temp")
# else:
#     TMP_DIR = Path("/tmp")

# TMP_DIR.mkdir(exist_ok=True)

# STATE_FILE = TMP_DIR / "webots_state.pkl"
# ACTION_FILE = TMP_DIR / "webots_action.pkl"


# # ================
# #  FILE HELPERS
# # ================
# def atomic_write_pickle(path: Path, obj):
#     """Windows-safe atomic write: temp file -> replace."""
#     tmp = path.with_suffix("." + str(uuid.uuid4()) + ".tmp")
#     with open(tmp, "wb") as f:
#         pickle.dump(obj, f)
#     tmp.replace(path)


# def safe_read_pickle(path: Path):
#     """Read pickle safely with small retries to avoid partial reads."""
#     if not path.exists() or path.stat().st_size == 0:
#         return None

#     for _ in range(5):
#         try:
#             with open(path, "rb") as f:
#                 return pickle.load(f)
#         except (EOFError, pickle.UnpicklingError):
#             time.sleep(0.01)
#     return None


# class SimpleLandingEnv(gym.Env):
#     """Simple environment for vision-based landing."""

#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         # Observation: [dx, dy, altitude, visible]
#         self.observation_space = spaces.Box(
#             low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 20.0, 1.0], dtype=np.float32),
#             dtype=np.float32,
#         )

#         # Action: [delta_x, delta_y, delta_z] normalized
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
#             dtype=np.float32,
#         )

#         self.current_obs = np.zeros(4, dtype=np.float32)
#         self.episode_count = 0

#         # Safe "cleanup": don't unlink (Windows may still have file open),
#         # just overwrite with empty bytes.
#         for f in [STATE_FILE, ACTION_FILE]:
#             try:
#                 with open(f, "wb") as fp:
#                     fp.write(b"")
#             except Exception:
#                 pass

#         print("[Env] Initialized - waiting for Webots to start...")

#     # -----------------------------
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         timeout = 10.0
#         start = time.time()

#         while time.time() - start < timeout:
#             state = safe_read_pickle(STATE_FILE)
#             if state is not None and "obs" in state:
#                 self.current_obs = np.asarray(state["obs"], dtype=np.float32)
#                 self.episode_count += 1
#                 return self.current_obs, {}
#             time.sleep(0.01)

#         print("[Env] Warning: Webots not responding, returning zeros")
#         self.current_obs = np.zeros(4, dtype=np.float32)
#         return self.current_obs, {}

#     # -----------------------------
#     def step(self, action):
#         # ---- send action to Webots (atomic) ----
#         try:
#             action = np.array(action, dtype=np.float32)
#             atomic_write_pickle(ACTION_FILE, action)
#         except Exception as e:
#             print(f"[Env] Error sending action: {e}")

#         # ---- wait for new state from Webots ----
#         timeout = 2.0
#         start = time.time()
#         state = None

#         while time.time() - start < timeout:
#             state = safe_read_pickle(STATE_FILE)
#             if state is not None and "obs" in state:
#                 break
#             time.sleep(0.01)

#         if state is None:
#             # Timeout: keep previous obs, end episode with penalty
#             return (
#                 self.current_obs,
#                 -1.0,
#                 True,   # terminated
#                 False,  # truncated
#                 {"timeout": True},
#             )

#         # Normal case
#         self.current_obs = np.asarray(state.get("obs", self.current_obs), dtype=np.float32)
#         reward = float(state.get("reward", 0.0))
#         done = bool(state.get("done", False))
#         success = float(state.get("success", 0.0))

#         info = {
#             "success": success,
#             "step": state.get("step", None),
#             "episode": state.get("episode", None),
#             "stage": state.get("stage", 0),
#             "stage_name": state.get("stage_name", ""),
#             "termination_reason": state.get("termination_reason", "unknown"),
#         }

#         return self.current_obs, reward, done, False, info

#     # -----------------------------
#     def close(self):
#         print("[Env] Closing environment")
#         for f in [STATE_FILE, ACTION_FILE]:
#             try:
#                 with open(f, "wb") as fp:
#                     fp.write(b"")
#             except Exception:
#                 pass


# # ---------------
# # Standalone test
# # ---------------
# if __name__ == "__main__":
#     print("Testing SimpleLandingEnv...")
#     env = SimpleLandingEnv()
#     obs, info = env.reset()
#     print("Initial obs:", obs)

#     for i in range(5):
#         action = env.action_space.sample()
#         obs, reward, done, truncated, info = env.step(action)
#         print(f"Step {i+1}: reward={reward:.2f}, done={done}, info_keys={list(info.keys())}")
#         if done:
#             obs, info = env.reset()

#     env.close()



# """
# Robust Webots <-> Gymnasium file-based communication environment
# Safe on Windows, prevents WinError 32, incomplete pickle reads, and race conditions.
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import pickle
# import time
# from pathlib import Path
# import os
# import tempfile
# import uuid

# # Cross-platform tmp dir
# if os.name == "nt":
#     TMP_DIR = Path("C:/temp")
# else:
#     TMP_DIR = Path("/tmp")

# TMP_DIR.mkdir(exist_ok=True)

# STATE_FILE = TMP_DIR / "webots_state.pkl"
# ACTION_FILE = TMP_DIR / "webots_action.pkl"


# # ===========================
# #  ATOMIC FILE HELPERS
# # ===========================
# def atomic_write_pickle(path: Path, obj):
#     """Windows-safe atomic write: write to temp → rename."""
#     tmp = path.with_suffix("." + str(uuid.uuid4()) + ".tmp")

#     with open(tmp, "wb") as f:
#         pickle.dump(obj, f)

#     try:
#         tmp.replace(path)  # atomic on Windows & Linux
#     except PermissionError:
#         # Webots might still read → retry once
#         time.sleep(0.01)
#         tmp.replace(path)


# def safe_read_pickle(path: Path):
#     """Reads pickle with retry logic avoiding race conditions."""
#     MAX_RETRY = 5
#     for _ in range(MAX_RETRY):
#         try:
#             with open(path, "rb") as f:
#                 return pickle.load(f)
#         except (EOFError, pickle.UnpicklingError):
#             time.sleep(0.01)
#     return None


# # ===========================
# #  GYM ENVIRONMENT
# # ===========================
# class SimpleLandingEnv(gym.Env):
#     """Robust file-based Webots landing environment."""

#     metadata = {"render_modes": []}

#     def __init__(self):
#         super().__init__()

#         # Observation: [dx, dy, altitude, visible]
#         self.observation_space = spaces.Box(
#             low=np.array([-1, -1, 0, 0], dtype=np.float32),
#             high=np.array([1, 1, 20, 1], dtype=np.float32),
#             dtype=np.float32,
#         )

#         # Actions: [dx, dy, dz]
#         self.action_space = spaces.Box(
#             low=np.array([-1, -1, -1], dtype=np.float32),
#             high=np.array([1, 1, 1], dtype=np.float32),
#             dtype=np.float32,
#         )

#         self.current_obs = np.zeros(4, dtype=np.float32)
#         self.episode_count = 0

#         # Safe cleanup without unlink() (Windows cannot unlink locked files)
#         self._reset_files()

#         print("[Env] Initialized. Waiting for Webots controller...")

#     # ------------------------------------
#     def _reset_files(self):
#         """Safe file cleanup without unlink()"""
#         for f in [STATE_FILE, ACTION_FILE]:
#             try:
#                 with open(f, "wb") as fp:
#                     fp.write(b"")  # empty file
#             except Exception:
#                 pass

#     # ------------------------------------
#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)

#         # Wait for Webots to produce a state
#         timeout_sec = 10
#         start = time.time()

#         while time.time() - start < timeout_sec:
#             if STATE_FILE.exists() and STATE_FILE.stat().st_size > 0:
#                 state = safe_read_pickle(STATE_FILE)
#                 if state:
#                     self.current_obs = state["obs"].astype(np.float32)
#                     self.episode_count += 1
#                     return self.current_obs, {}
#             time.sleep(0.01)

#         print("[Env] Warning: No initial state from Webots — returning zeros")
#         return self.current_obs, {}

#     # ------------------------------------
#     def step(self, action):
#         # Write action atomically
#         try:
#             action = np.array(action, dtype=np.float32)
#             atomic_write_pickle(ACTION_FILE, action)
#         except Exception as e:
#             print(f"[Env] Error writing action: {e}")

#         # Wait for Webots to update state
#         timeout_sec = 2.0
#         start = time.time()
#         state = None

#         while time.time() - start < timeout_sec:
#             if STATE_FILE.stat().st_size > 0:
#                 state = safe_read_pickle(STATE_FILE)
#                 if state:
#                     break
#             time.sleep(0.01)

#         if state is None:
#             # timeout: keep previous obs
#             return (
#                 self.current_obs,
#                 -1.0,
#                 True,   # done
#                 False,  # truncated
#                 {"timeout": True},
#             )

#         # Valid state received
#         self.current_obs = state["obs"].astype(np.float32)
#         reward = float(state.get("reward", 0))
#         done = bool(state.get("done", False))
#         success = float(state.get("success", 0))

#         info = {"success": success}

#         return self.current_obs, reward, done, False, info

#     # ------------------------------------
#     def close(self):
#         """Do NOT unlink(), Windows cannot delete locked files."""
#         print("[Env] Closing.")
#         self._reset_files()


# # ----------------------------
# # Standalone test
# # ----------------------------
# if __name__ == "__main__":
#     print("TEST MODE — waiting for Webots...")

#     env = SimpleLandingEnv()
#     obs, info = env.reset()
#     print("Initial obs:", obs)

#     for i in range(5):
#         action = env.action_space.sample()
#         obs, reward, done, truncated, info = env.step(action)
#         print(f"Step {i+1}: obs={obs}, reward={reward}, done={done}, info={info}")

#     env.close()
