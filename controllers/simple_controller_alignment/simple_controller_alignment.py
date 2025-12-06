# --- FILE: simple_controller_alignment_pipes.py ---
"""
Fixed named-pipe Webots Supervisor (server) for alignment-only environment.
- Persistent pipe handles (no open-per-message)
- Robust connect/retry logic (Linux FIFOs & Windows named-pipes)
- Non-blocking reads with select on Unix
- Consistent little-endian unsigned-int length prefix
- Clear logging and timeouts to avoid deadlock
"""

from controller import Supervisor
import numpy as np
import cv2
import json
import csv
import os
import time
import struct
from pathlib import Path
import errno

# Windows-specific imports
if os.name == "nt":
    import win32pipe
    import win32file
    import pywintypes


# -------------------------- PATHS --------------------------
if os.name == "nt":
    BASE = Path("C:/temp")
else:
    BASE = Path("/tmp")

BASE.mkdir(exist_ok=True)
STEP_CSV = BASE / "controller_steps_alignment.csv"

if os.name == "nt":
    STATE_PIPE = r"\\.\pipe\webots_state"
    ACTION_PIPE = r"\\.\pipe\webots_action"
else:
    PIPE_DIR = Path("/tmp/webots_pipes")
    PIPE_DIR.mkdir(exist_ok=True)
    STATE_PIPE = str(PIPE_DIR / "webots_state")
    ACTION_PIPE = str(PIPE_DIR / "webots_action")

CURRIC_JSON = BASE / "webots_curriculum.json"

LITTLE_ENDIAN = True
LEN_FMT = '<I' if LITTLE_ENDIAN else 'I'


# -------------------------- CSV helpers --------------------------

def init_csv():
    with open(STEP_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "time", "episode", "step",
            "x", "y", "z",
            "yaw_deg",
            "dx", "dy", "pixel_error",
            "marker_visible", "marker_area",
            "tvec_x", "tvec_y", "tvec_z",
            "horizontal_dist",
            "reward", "r_pixel", "r_horizontal",
            "bonus_visible", "bonus_aligned",
            "stage", "stage_name", "termination_reason"
        ])


def append_csv(robot, ep, step, d):
    with open(STEP_CSV, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            robot.getTime(), ep, step,
            d["x"], d["y"], d["z"],
            d["yaw_deg"],
            d["dx"], d["dy"], d["pixel_error"],
            d["marker_visible"], d["marker_area"],
            d["tvec_x"], d["tvec_y"], d["tvec_z"],
            d["horizontal_dist"],
            d["reward"], d["r_pixel"], d["r_horizontal"],
            d["bonus_visible"], d["bonus_aligned"],
            d["stage"], d["stage_name"], d["termination_reason"]
        ])

init_csv()


# -------------------------- Pipe abstractions --------------------------
if os.name != "nt":
    import select


class PipeServer:
    """Persistent server-side endpoint for STATE (write) and ACTION (read) pipes."""

    def __init__(self, state_path, action_path, logger=print):
        self.state_path = state_path
        self.action_path = action_path
        self.state_fd = None  # write FD
        self.action_fd = None  # read FD
        self.logger = logger

    def create_if_needed(self):
        # create FIFOs
        for p in (self.state_path, self.action_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
            os.mkfifo(p, 0o666)
        self.logger(f"[PipeServer] FIFOs created: {self.state_path}, {self.action_path}")

    def open(self, timeout=10.0):
        start = time.time()
        # open write-end for state (will fail with ENXIO until reader opens)
        while time.time() - start < timeout:
            try:
                fd = os.open(self.state_path, os.O_WRONLY | os.O_NONBLOCK)
                # convert to blocking file object for simpler writes
                self.state_fd = fd
                self.logger("[PipeServer] state pipe opened for writing")
                break
            except OSError as e:
                if e.errno in (errno.ENXIO, errno.ENOENT):
                    time.sleep(0.05)
                    continue
                else:
                    raise
        if self.state_fd is None:
            self.logger("[PipeServer] WARNING: state pipe open timeout (no reader)")

        # open read-end for action
        start = time.time()
        while time.time() - start < timeout:
            try:
                fd = os.open(self.action_path, os.O_RDONLY | os.O_NONBLOCK)
                self.action_fd = fd
                self.logger("[PipeServer] action pipe opened for reading")
                break
            except OSError as e:
                if e.errno in (errno.ENOENT,):
                    time.sleep(0.05)
                    continue
                else:
                    raise
        if self.action_fd is None:
            self.logger("[PipeServer] WARNING: action pipe open timeout")

    def write_state(self, data: dict):
        if self.state_fd is None:
            return
        try:
            json_bytes = json.dumps(data).encode('utf-8')
            packed = struct.pack(LEN_FMT, len(json_bytes)) + json_bytes
            # write all bytes
            os.write(self.state_fd, packed)
        except BrokenPipeError:
            self.logger("[PipeServer] BrokenPipe when writing state")
        except Exception as e:
            self.logger(f"[PipeServer] write error: {e}")

    def read_action(self, timeout=0.01):
        """Non-blocking read of an action message from the client."""
        if not self.action_handle:
            return None
        try:
            # PeekNamedPipe returns (hr, data, avail, messageLength)
            hr, data, avail, msg_len = win32pipe.PeekNamedPipe(self.action_handle, 0)
            if avail == 0:
                # no data in pipe right now
                return None

            # Now there is data; first read the length prefix
            _, lb = win32file.ReadFile(self.action_handle, struct.calcsize(LEN_FMT))
            length = struct.unpack(LEN_FMT, lb)[0]

            # Then read the JSON payload
            _, jb = win32file.ReadFile(self.action_handle, length)
            return json.loads(jb.decode("utf-8"))

        except Exception as e:
            # Don't kill the simulation on pipe glitches; just log once in a while if needed
            # self.logger(f"[PipeServer-WIN] read_action error: {e}")
            print(f"[PipeServer-WIN] read_action error: {e}")
            return None

class PipeServerWindows:
    def __init__(self, state_name, action_name, logger=print):
        self.state_name = state_name
        self.action_name = action_name
        self.state_handle = None
        self.action_handle = None
        self.logger = logger

    def open(self, timeout=10.0):
        # Create named pipes and wait for Python client
        self.logger("[PipeServer-WIN] creating named pipes")
        state_handle = win32pipe.CreateNamedPipe(
            self.state_name,
            win32pipe.PIPE_ACCESS_OUTBOUND,
            win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_WAIT,
            1, 65536, 65536, 0, None
        )
        action_handle = win32pipe.CreateNamedPipe(
            self.action_name,
            win32pipe.PIPE_ACCESS_INBOUND,
            win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_WAIT,
            1, 65536, 65536, 0, None
        )
        self.logger("[PipeServer-WIN] waiting for client to connect...")
        try:
            win32pipe.ConnectNamedPipe(state_handle, None)
            self.logger("[PipeServer-WIN] state client connected")
            win32pipe.ConnectNamedPipe(action_handle, None)
            self.logger("[PipeServer-WIN] action client connected")
            self.state_handle = state_handle
            self.action_handle = action_handle
        except Exception as e:
            self.logger(f"[PipeServer-WIN] ConnectNamedPipe error: {e}")

    def write_state(self, data: dict):
        if not self.state_handle:
            return
        try:
            jb = json.dumps(data).encode('utf-8')
            win32file.WriteFile(self.state_handle, struct.pack(LEN_FMT, len(jb)))
            win32file.WriteFile(self.state_handle, jb)
        except Exception as e:
            self.logger(f"[PipeServer-WIN] write error: {e}")

    def read_action(self, timeout=0.01):
        """Robust non-blocking read compatible with ALL pywin32 versions."""
        if not self.action_handle:
            return None

        try:
            peek_result = win32pipe.PeekNamedPipe(self.action_handle, 0)

            # Case A: OLD pywin32 → returns 3-tuple (data, avail, messageLength)
            if len(peek_result) == 3:
                data, avail, msg_len = peek_result

            # Case B: NEW pywin32 → returns 4-tuple (hr, data, avail, messageLength)
            elif len(peek_result) == 4:
                hr, data, avail, msg_len = peek_result

            else:
                # unexpected format
                return None

            # If nothing in pipe → no action
            if avail == 0:
                return None

            # Read the length prefix
            _, lb = win32file.ReadFile(self.action_handle, struct.calcsize(LEN_FMT))
            length = struct.unpack(LEN_FMT, lb)[0]

            # Read the JSON payload
            _, jb = win32file.ReadFile(self.action_handle, length)
            return json.loads(jb.decode("utf-8"))

        except Exception as e:
            # Comment out to avoid spam OR leave it enabled for debugging
            # self.logger(f"[PipeServer-WIN] read_action error: {e}")
            return None

# -------------------------- Setup pipes --------------------------

if os.name == "nt":
    pipe_server = PipeServerWindows(STATE_PIPE, ACTION_PIPE)
    pipe_server.open()
else:
    pipe_server = PipeServer(STATE_PIPE, ACTION_PIPE)
    # create & open
    try:
        pipe_server.create_if_needed()
    except Exception as e:
        print(f"[PipeServer] create FIFO error (may already exist): {e}")
    pipe_server.open(timeout=15.0)


# -------------------------- Supervisor & devices --------------------------
robot = Supervisor()
TIME_STEP = int(robot.getBasicTimeStep())

cam = robot.getDevice("camera")
cam.enable(TIME_STEP)

self_node = robot.getSelf()
trans_field = self_node.getField("translation")
rot_field = self_node.getField("rotation")

aruco_box = robot.getFromDef("ARUCO_BOX")
if aruco_box is None:
    print("[ERROR] ARUCO_BOX DEF not found!")
    raise SystemExit

size_field = aruco_box.getField("size")
MIN_SCALE = 0.05
MAX_SCALE = 1.0

# Camera intrinsics
w = cam.getWidth()
h = cam.getHeight()
try:
    hfov = cam.getFov()
except:
    hfov = 1.0472

fx = 0.5 * w / np.tan(hfov / 2)
fy = fx
cx, cy = w / 2, h / 2
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
dist = np.zeros(5, dtype=np.float32)

# ArUco
ARUCO_SIZE_M = 0.8
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
PARAMS.adaptiveThreshConstant = 4.0
PARAMS.polygonalApproxAccuracyRate = 0.08
PARAMS.minMarkerPerimeterRate = 0.02
PARAMS.minDistanceToBorder = 1
detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)

# Curriculum
CURRIC = [
    {"name": "Stage 1: Very Easy", "min_h": 2, "max_h": 4, "lateral": 1, "target_sr": 0.75, "align_thresh": 0.08},
    {"name": "Stage 2: Easy", "min_h": 3, "max_h": 7, "lateral": 2, "target_sr": 0.70, "align_thresh": 0.06},
    {"name": "Stage 3: Medium", "min_h": 6, "max_h": 12, "lateral": 3, "target_sr": 0.65, "align_thresh": 0.05},
    {"name": "Stage 4: Hard", "min_h": 10, "max_h": 20, "lateral": 5, "target_sr": 0.60, "align_thresh": 0.04},
    {"name": "Stage 5: Expert", "min_h": 15, "max_h": 30, "lateral": 7, "target_sr": 0.55, "align_thresh": 0.03},
]

current_stage = 0
episode = 0
step_count = 0
success_hist = []
state_version = 0


def get_stage():
    global current_stage
    d = None
    try:
        if CURRIC_JSON.exists():
            with open(CURRIC_JSON, 'r', encoding='utf-8') as f:
                d = json.load(f)
    except Exception:
        d = None
    if d and 'stage' in d:
        current_stage = int(d['stage'])
    return CURRIC[current_stage]


# Reset position (same as original but kept)

def reset_position():
    global step_count
    MAX_TRIES = 20
    for attempt in range(MAX_TRIES):
        st = get_stage()
        lat = st["lateral"]
        x = np.random.uniform(-lat, lat)
        y = np.random.uniform(-lat, lat)
        z = np.random.uniform(st["min_h"], st["max_h"])
        yaw = np.random.uniform(-np.pi, np.pi)
        trans_field.setSFVec3f([x, y, z])
        rot_field.setSFRotation([0, 0, 1, yaw])
        step_count = 0
        for _ in range(10):
            robot.step(TIME_STEP)
        img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and 0 in ids.flatten():
            print(f"[RESET] Stage {current_stage} OK after {attempt + 1} tries.")
            return
    st = get_stage()
    z_fallback = max(3.0, st["min_h"])
    trans_field.setSFVec3f([0.0 + np.random.uniform(-1, 1), 0.0 + np.random.uniform(-0.5, 0.5), z_fallback])
    rot_field.setSFRotation([0, 0, 1, 0])
    robot.step(TIME_STEP)
    print("[RESET] WARNING: Fallback position used.")

reset_position()


# -------------------------- Main loop --------------------------
print("[Webots] Starting main control loop...")

while robot.step(TIME_STEP) != -1:
    step_count += 1
    state_version += 1

    img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)
    marker_visible = False
    dx = dy = pixel_error = 0.0
    marker_area = 0.0
    tvec = np.zeros(3)

    if ids is not None:
        ids_f = ids.flatten()
        if 0 in ids_f:
            idx = int(np.where(ids_f == 0)[0][0])
            pts = corners[idx][0]
            marker_visible = True
            center = pts.mean(axis=0)
            dx = (center[0] - cx) / cx
            dy = (center[1] - cy) / cy
            pixel_error = float(np.sqrt(dx * dx + dy * dy))
            marker_area = float(cv2.contourArea(pts))
            if marker_area < 5 or pixel_error > 2.0:
                marker_visible = False
            if marker_visible:
                try:
                    img_pts = pts.astype(np.float32)
                    s = ARUCO_SIZE_M
                    obj_pts = np.array([
                        [-s / 2, s / 2, 0],
                        [s / 2, s / 2, 0],
                        [s / 2, -s / 2, 0],
                        [-s / 2, -s / 2, 0],
                    ], dtype=np.float32)
                    ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist)
                    if ok:
                        tvec = tvec_sol.flatten()
                except Exception:
                    tvec = np.zeros(3)

    pos = np.array(trans_field.getSFVec3f())
    x, y, z = pos

    if z <= 2:
        scale = 0.1
    elif z <= 5:
        scale = 0.3
    else:
        scale = 1.0
    scale = min(MAX_SCALE, max(MIN_SCALE, scale))
    size_field.setSFVec3f([scale, scale, 0.01])

    yaw = rot_field.getSFRotation()[3]
    yaw_deg = float(np.degrees(yaw))
    horizontal_dist = float(np.sqrt(x * x + y * y))
    st = get_stage()

    # Reward
    r_pixel = -5.0 * pixel_error if marker_visible else -2.0
    r_horizontal = -0.1 * horizontal_dist
    bonus_visible = 0.5 if marker_visible else 0.0
    bonus_aligned = 0.0
    align_thresh = st["align_thresh"]
    if marker_visible and pixel_error < align_thresh:
        alignment_quality = 1.0 - (pixel_error / align_thresh)
        bonus_aligned = 5.0 * alignment_quality
    reward = r_pixel + r_horizontal + bonus_visible + bonus_aligned

    done = False
    success = False
    term = "ongoing"
    if marker_visible and pixel_error < align_thresh:
        done = True
        success = True
        term = "aligned_success"
        success_hist.append(1)
    elif step_count > 800:
        done = True
        term = "timeout"
        success_hist.append(0)

    append_csv(robot, episode, step_count, {
        "x": x, "y": y, "z": z,
        "yaw_deg": yaw_deg,
        "dx": dx, "dy": dy,
        "pixel_error": pixel_error,
        "marker_visible": int(marker_visible),
        "marker_area": marker_area,
        "tvec_x": float(tvec[0]),
        "tvec_y": float(tvec[1]),
        "tvec_z": float(tvec[2]),
        "horizontal_dist": horizontal_dist,
        "reward": reward,
        "r_pixel": r_pixel,
        "r_horizontal": r_horizontal,
        "bonus_visible": bonus_visible,
        "bonus_aligned": bonus_aligned,
        "stage": current_stage,
        "stage_name": st["name"],
        "termination_reason": term
    })

    # Send state via pipe
    state_payload = {
        "state_version": int(state_version),
        "obs": [float(dx), float(dy), float(z), float(marker_visible)],
        "reward": float(reward),
        "done": bool(done),
        "success": bool(success),
        "episode": int(episode),
        "step": int(step_count),
        "stage": int(current_stage),
        "stage_name": st["name"],
        "termination_reason": term,
        "reward_components": {
            "pixel": float(r_pixel),
            "horizontal": float(r_horizontal),
            "bonus_visible": float(bonus_visible),
            "bonus_aligned": float(bonus_aligned),
        }
    }

    try:
        pipe_server.write_state(state_payload)
    except Exception as e:
        print(f"[Webots] Pipe write error: {e}")

    # Read action
    a = None
    try:
        a = pipe_server.read_action()
    except Exception:
        if a is None:
            print("[DEBUG] No action received")
        else:
            print("[DEBUG] Received action:", a)

    action_vec = np.zeros(2, dtype=float)
    if isinstance(a, dict) and "action" in a:
        try:
            action_vec = np.array(a["action"], dtype=float)
        except Exception:
            action_vec = np.zeros(2, dtype=float)

    # Apply action (2D only)
    if not done:
        action_vec = np.clip(action_vec, -1.0, 1.0)
        movement_scale = 0.04 * (0.3 + 0.7 * np.exp(-0.08 * z))
        new_x = pos[0] + action_vec[0] * movement_scale
        new_y = pos[1] + action_vec[1] * movement_scale
        new_z = pos[2]
        if abs(new_x) > 30.0 or abs(new_y) > 30.0:
            done = True
            term = "bounds"
            success_hist.append(0)
        else:
            trans_field.setSFVec3f([new_x, new_y, new_z])

    # Episode termination and curriculum update
    if done:
        print(f"[EP {episode}] {term} | steps={step_count} | success={success} | pixel_err={pixel_error:.4f}")
        episode += 1
        recent = success_hist[-60:] if len(success_hist) >= 10 else success_hist
        recent_sr = float(np.mean(recent)) if recent else 0.0
        up_target = CURRIC[current_stage]["target_sr"]
        down_target = up_target * 0.5
        if recent_sr >= up_target and current_stage < len(CURRIC) - 1:
            current_stage += 1
            print(f"[CURRICULUM] ↑ Stage {current_stage} ({CURRIC[current_stage]['name']})")
        elif recent_sr <= down_target and current_stage > 0:
            current_stage -= 1
            print(f"[CURRICULUM] ↓ Stage {current_stage} ({CURRIC[current_stage]['name']})")
        try:
            with open(CURRIC_JSON, 'w', encoding='utf-8') as f:
                json.dump({"stage": current_stage}, f)
        except Exception:
            pass
        robot.step(TIME_STEP * 5)
        reset_position()


