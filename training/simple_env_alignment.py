"""
simple_env_alignment.py
Alignment-only Gymnasium env that talks to Webots via named pipes.

- pipe_id selects which Webots instance (and PIPE_ID) to use
- Observation: [dx, dy, altitude_z, visible]
- Action: [dx, dy] ∈ [-1, 1]
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import json
import time
import os
import struct
from pathlib import Path
import errno

LITTLE_ENDIAN = True
LEN_FMT = "<I" if LITTLE_ENDIAN else "I"

if os.name != "nt":
    import select
else:
    import win32file
    import win32pipe
    import pywintypes


# --------------------------------------------------------------------------
# Pipe clients
# --------------------------------------------------------------------------
class PipeClientUnix:
    def __init__(self, state_path, action_path, logger=print):
        self.state_path = state_path
        self.action_path = action_path
        self.state_fd = None  # read
        self.action_fd = None  # write
        self.logger = logger

    def open(self, timeout=15.0):
        start = time.time()
        while time.time() - start < timeout:
            try:
                self.state_fd = os.open(self.state_path, os.O_RDONLY | os.O_NONBLOCK)
                self.logger(f"[PipeClient] state pipe opened (read): {self.state_path}")
                break
            except OSError as e:
                if e.errno in (errno.ENOENT,):
                    time.sleep(0.05)
                    continue
                raise

        start = time.time()
        while time.time() - start < timeout:
            try:
                self.action_fd = os.open(self.action_path, os.O_WRONLY | os.O_NONBLOCK)
                self.logger(f"[PipeClient] action pipe opened (write): {self.action_path}")
                break
            except OSError as e:
                if e.errno in (errno.ENXIO, errno.ENOENT):
                    time.sleep(0.05)
                    continue
                raise

    def read_state(self, timeout=3.0):
        if self.state_fd is None:
            return None

        end_time = time.time() + timeout
        while time.time() < end_time:
            rlist, _, _ = select.select([self.state_fd], [], [], 0.05)
            if not rlist:
                continue

            try:
                lb = os.read(self.state_fd, struct.calcsize(LEN_FMT))
                if len(lb) < struct.calcsize(LEN_FMT):
                    continue
                length = struct.unpack(LEN_FMT, lb)[0]
                payload = b""
                while len(payload) < length:
                    chunk = os.read(self.state_fd, length - len(payload))
                    if not chunk:
                        break
                    payload += chunk
                if len(payload) != length:
                    continue
                return json.loads(payload.decode("utf-8"))
            except Exception as e:
                self.logger(f"[PipeClient] read_state error: {e}")
                return None
        return None

    def write_action(self, data: dict):
        if self.action_fd is None:
            return
        try:
            jb = json.dumps(data).encode("utf-8")
            buf = struct.pack(LEN_FMT, len(jb)) + jb
            os.write(self.action_fd, buf)
        except Exception as e:
            self.logger(f"[PipeClient] write_action error: {e}")


class PipeClientWindows:
    def __init__(self, state_name, action_name, logger=print):
        self.state_name = state_name
        self.action_name = action_name
        self.state_handle = None
        self.action_handle = None
        self.logger = logger

    def open(self, timeout=15.0):
        start = time.time()
        while time.time() - start < timeout:
            try:
                self.state_handle = win32file.CreateFile(
                    self.state_name,
                    win32file.GENERIC_READ,
                    0, None,
                    win32file.OPEN_EXISTING,
                    0, None
                )
                self.logger(f"[PipeClient-WIN] state opened: {self.state_name}")
                break
            except pywintypes.error:
                time.sleep(0.05)

        start = time.time()
        while time.time() - start < timeout:
            try:
                self.action_handle = win32file.CreateFile(
                    self.action_name,
                    win32file.GENERIC_WRITE,
                    0, None,
                    win32file.OPEN_EXISTING,
                    0, None
                )
                self.logger(f"[PipeClient-WIN] action opened: {self.action_name}")
                break
            except pywintypes.error:
                time.sleep(0.05)

    def read_state(self, timeout=3.0):
        try:
            _, lb = win32file.ReadFile(self.state_handle, struct.calcsize(LEN_FMT))
            length = struct.unpack(LEN_FMT, lb)[0]
            _, jb = win32file.ReadFile(self.state_handle, length)
            return json.loads(jb.decode("utf-8"))
        except Exception:
            return None

    def write_action(self, data: dict):
        try:
            jb = json.dumps(data).encode("utf-8")
            win32file.WriteFile(self.action_handle, struct.pack(LEN_FMT, len(jb)))
            win32file.WriteFile(self.action_handle, jb)
        except Exception:
            return


# --------------------------------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------------------------------
class AlignmentEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, pipe_id: int = 0):
        super().__init__()

        if os.name == "nt":
            state_pipe = fr"\\.\pipe\webots_state_{pipe_id}"
            action_pipe = fr"\\.\pipe\webots_action_{pipe_id}"
            self.client = PipeClientWindows(state_pipe, action_pipe)
        else:
            PIPE_DIR = Path("/tmp/webots_pipes")
            PIPE_DIR.mkdir(exist_ok=True)
            state_pipe = str(PIPE_DIR / f"webots_state_{pipe_id}")
            action_pipe = str(PIPE_DIR / f"webots_action_{pipe_id}")
            self.client = PipeClientUnix(state_pipe, action_pipe)

        self.pipe_id = pipe_id
        self.client.open(timeout=15.0)

        # obs = [dx, dy, altitude_z, visible]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 40.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # action = [dx, dy]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        self.current_obs = np.zeros(4, dtype=np.float32)
        self.state_version = -1
        self.episode_reward = 0.0
        self.episode_length = 0

        print(f"[AlignmentEnv] Initialized for pipe_id={pipe_id}")

    # ----------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        data = self.client.read_state(timeout=8.0)

        self.episode_reward = 0.0
        self.episode_length = 0

        if data is None:
            print(f"[AlignmentEnv {self.pipe_id}] WARNING: no initial state, using zeros")
            self.current_obs = np.zeros(4, dtype=np.float32)
            self.state_version = -1
            return self.current_obs, {}

        self.state_version = int(data.get("state_version", 0))
        self.current_obs = np.array(data["obs"], dtype=np.float32)

        print(f"[AlignmentEnv {self.pipe_id}] Reset complete. Initial obs: {self.current_obs}")

        return self.current_obs, {}

    # ----------------------------------------------------------
    def step(self, action):
        self.client.write_action({"action": list(map(float, action))})

        t0 = time.time()
        timeout = 3.0
        new_state = None

        while time.time() - t0 < timeout:
            s = self.client.read_state(timeout=0.5 if os.name != "nt" else 0)
            if s is None:
                time.sleep(0.005)
                continue
            v = int(s.get("state_version", -1))
            if v != self.state_version:
                new_state = s
                break
            time.sleep(0.002)

        if new_state is None:
            print(f"[AlignmentEnv {self.pipe_id}] WARNING: state timeout")
            return self.current_obs, -1.0, True, False, {"timeout": True}

        self.state_version = int(new_state.get("state_version", self.state_version))
        self.current_obs = np.array(new_state["obs"], dtype=np.float32)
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
            "reward_components": new_state.get("reward_components", {}),
        }

        if done:
            self.episode_reward = 0.0
            self.episode_length = 0

        return self.current_obs, reward, done, False, info

    # ----------------------------------------------------------
    def close(self):
        print(f"[AlignmentEnv {self.pipe_id}] Closed")


if __name__ == "__main__":
    env = AlignmentEnv(pipe_id=0)
    obs, _ = env.reset()
    print("Initial obs:", obs)
    for i in range(5):
        a = env.action_space.sample()
        obs, r, d, tr, info = env.step(a)
        print(f"step {i}: r={r}, done={d}, obs={obs}")
        if d:
            break
    env.close()











# """
# simple_env_alignment.py - Alignment env with per-instance pipe_id

# - pipe_id selects which Webots instance (and pipes) to talk to
# - Works with SAC / PPO / TD3 (Stable-Baselines3)
# """

# import gymnasium as gym
# from gymnasium import spaces
# import numpy as np
# import json
# import time
# import os
# import struct
# from pathlib import Path
# import errno

# if os.name == "nt":
#     import win32file
#     import win32pipe
#     import pywintypes
# else:
#     import select

# LITTLE_ENDIAN = True
# LEN_FMT = "<I" if LITTLE_ENDIAN else "I"


# class PipeClientUnix:
#     def __init__(self, state_path, action_path, logger=print):
#         self.state_path = state_path
#         self.action_path = action_path
#         self.state_fd = None  # read
#         self.action_fd = None  # write
#         self.logger = logger

#     def open(self, timeout=15.0):
#         start = time.time()
#         # state read
#         while time.time() - start < timeout:
#             try:
#                 fd = os.open(self.state_path, os.O_RDONLY | os.O_NONBLOCK)
#                 self.state_fd = fd
#                 self.logger(f"[PipeClient] state pipe opened for reading: {self.state_path}")
#                 break
#             except OSError as e:
#                 if e.errno in (errno.ENOENT,):
#                     time.sleep(0.05)
#                     continue
#                 else:
#                     raise
#         start = time.time()
#         while time.time() - start < timeout:
#             try:
#                 fd = os.open(self.action_path, os.O_WRONLY | os.O_NONBLOCK)
#                 self.action_fd = fd
#                 self.logger(f"[PipeClient] action pipe opened for writing: {self.action_path}")
#                 break
#             except OSError as e:
#                 if e.errno in (errno.ENXIO, errno.ENOENT):
#                     time.sleep(0.05)
#                     continue
#                 else:
#                     raise

#     def read_state(self, timeout=3.0):
#         if self.state_fd is None:
#             return None
#         start = time.time()
#         while time.time() - start < timeout:
#             rlist, _, _ = select.select([self.state_fd], [], [], 0.05)
#             if not rlist:
#                 continue
#             try:
#                 lb = os.read(self.state_fd, struct.calcsize(LEN_FMT))
#                 if len(lb) < struct.calcsize(LEN_FMT):
#                     continue
#                 length = struct.unpack(LEN_FMT, lb)[0]
#                 payload = b""
#                 while len(payload) < length:
#                     chunk = os.read(self.state_fd, length - len(payload))
#                     if not chunk:
#                         break
#                     payload += chunk
#                 if len(payload) != length:
#                     continue
#                 return json.loads(payload.decode("utf-8"))
#             except Exception as e:
#                 self.logger(f"[PipeClient] read_state error: {e}")
#                 return None
#         return None

#     def write_action(self, data: dict):
#         if self.action_fd is None:
#             return
#         try:
#             jb = json.dumps(data).encode("utf-8")
#             os.write(self.action_fd, struct.pack(LEN_FMT, len(jb)) + jb)
#         except BrokenPipeError:
#             self.logger("[PipeClient] BrokenPipe when writing action")
#         except Exception as e:
#             self.logger(f"[PipeClient] write_action error: {e}")


# class PipeClientWindows:
#     def __init__(self, state_name, action_name, logger=print):
#         self.state_name = state_name
#         self.action_name = action_name
#         self.state_handle = None
#         self.action_handle = None
#         self.logger = logger

#     def open(self, timeout=15.0):
#         start = time.time()
#         while time.time() - start < timeout:
#             try:
#                 self.state_handle = win32file.CreateFile(
#                     self.state_name,
#                     win32file.GENERIC_READ,
#                     0, None,
#                     win32file.OPEN_EXISTING,
#                     0, None
#                 )
#                 self.logger(f"[PipeClient-WIN] state opened: {self.state_name}")
#                 break
#             except pywintypes.error:
#                 time.sleep(0.05)
#         start = time.time()
#         while time.time() - start < timeout:
#             try:
#                 self.action_handle = win32file.CreateFile(
#                     self.action_name,
#                     win32file.GENERIC_WRITE,
#                     0, None,
#                     win32file.OPEN_EXISTING,
#                     0, None
#                 )
#                 self.logger(f"[PipeClient-WIN] action opened: {self.action_name}")
#                 break
#             except pywintypes.error:
#                 time.sleep(0.05)

#     def read_state(self, timeout=3.0):
#         try:
#             _, lb = win32file.ReadFile(self.state_handle, struct.calcsize(LEN_FMT))
#             length = struct.unpack(LEN_FMT, lb)[0]
#             _, jb = win32file.ReadFile(self.state_handle, length)
#             return json.loads(jb.decode("utf-8"))
#         except Exception:
#             return None

#     def write_action(self, data: dict):
#         try:
#             jb = json.dumps(data).encode("utf-8")
#             win32file.WriteFile(self.action_handle, struct.pack(LEN_FMT, len(jb)))
#             win32file.WriteFile(self.action_handle, jb)
#         except Exception:
#             return


# class AlignmentEnv(gym.Env):
#     metadata = {"render_modes": []}

#     def __init__(self, pipe_id: int = 0):
#         super().__init__()

#         # Decide which pipes to talk to
#         if os.name == "nt":
#             state_pipe = fr"\\.\pipe\webots_state_{pipe_id}"
#             action_pipe = fr"\\.\pipe\webots_action_{pipe_id}"
#             self.client = PipeClientWindows(state_pipe, action_pipe)
#         else:
#             PIPE_DIR = Path("/tmp/webots_pipes")
#             PIPE_DIR.mkdir(exist_ok=True)
#             state_pipe = str(PIPE_DIR / f"webots_state_{pipe_id}")
#             action_pipe = str(PIPE_DIR / f"webots_action_{pipe_id}")
#             self.client = PipeClientUnix(state_pipe, action_pipe)

#         self.pipe_id = pipe_id
#         self.client.open(timeout=15.0)

#         # obs = [dx, dy, altitude_z, visible]
#         self.observation_space = spaces.Box(
#             low=np.array([-1.0, -1.0, 0.0, 0.0], dtype=np.float32),
#             high=np.array([1.0, 1.0, 40.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         # action = [dx, dy]
#         self.action_space = spaces.Box(
#             low=np.array([-1.0, -1.0], dtype=np.float32),
#             high=np.array([1.0, 1.0], dtype=np.float32),
#             dtype=np.float32
#         )

#         self.current_obs = np.zeros(4, dtype=np.float32)
#         self.state_version = -1
#         self.episode_reward = 0.0
#         self.episode_length = 0

#         print(f"[AlignmentEnv] Initialized for pipe_id={pipe_id}")

#     def reset(self, seed=None, options=None):
#         super().reset(seed=seed)
#         data = self.client.read_state(timeout=8.0)
#         self.episode_reward = 0.0
#         self.episode_length = 0

#         if data is None:
#             print(f"[AlignmentEnv {self.pipe_id}] WARNING: no initial state, using zeros")
#             self.current_obs = np.zeros(4, dtype=np.float32)
#             self.state_version = -1
#             return self.current_obs, {}

#         self.state_version = int(data.get("state_version", 0))
#         self.current_obs = np.array(data["obs"], dtype=np.float32)
#         print(f"[AlignmentEnv {self.pipe_id}] Reset complete. Initial obs: {self.current_obs}")
#         return self.current_obs, {}

#     def step(self, action):
#         try:
#             self.client.write_action({"action": list(map(float, action))})
#         except Exception:
#             pass

#         # Wait for new state_version
#         t0 = time.time()
#         timeout = 3.0
#         new_state = None

#         while time.time() - t0 < timeout:
#             s = self.client.read_state(timeout=0.5 if os.name != "nt" else 0)
#             if s is None:
#                 time.sleep(0.005)
#                 continue
#             v = int(s.get("state_version", -1))
#             if v != self.state_version:
#                 new_state = s
#                 break
#             time.sleep(0.002)

#         if new_state is None:
#             print(f"[AlignmentEnv {self.pipe_id}] WARNING: state timeout")
#             return self.current_obs, -1.0, True, False, {"timeout": True}

#         self.state_version = int(new_state.get("state_version", self.state_version))
#         self.current_obs = np.array(new_state["obs"], dtype=np.float32)
#         reward = float(new_state["reward"])
#         done = bool(new_state["done"])
#         success = bool(new_state["success"])

#         self.episode_reward += reward
#         self.episode_length += 1

#         info = {
#             "success": success,
#             "stage": new_state.get("stage", 0),
#             "stage_name": new_state.get("stage_name", ""),
#             "termination_reason": new_state.get("termination_reason", "unknown"),
#             "episode_reward": float(self.episode_reward),
#             "episode_length": int(self.episode_length),
#             "reward_components": new_state.get("reward_components", {}),
#         }

#         if done:
#             self.episode_reward = 0.0
#             self.episode_length = 0

#         return self.current_obs, reward, done, False, info

#     def close(self):
#         print(f"[AlignmentEnv {self.pipe_id}] Closed")


# if __name__ == "__main__":
#     env = AlignmentEnv(pipe_id=0)
#     obs, info = env.reset()
#     print("Initial obs:", obs)
#     for i in range(3):
#         a = env.action_space.sample()
#         obs, r, d, tr, info = env.step(a)
#         print(f"step {i}: r={r}, done={d}, obs={obs}")
#         if d:
#             break
#     env.close()
