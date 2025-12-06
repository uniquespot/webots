# simple_controller.py
# Windows Named-Pipes synchronized Webots Supervisor controller
# - ArUco ID 0 detection
# - Synchronized loop: Python action -> step -> state
# - CSV logging
# - Curriculum (up/down)
# - Scaling: OPTION B (z<=2:0.1, 2<z<=5:0.3, else 1.0)
# - Movement profile: OPTION A (fast at high altitude)
#
# Requires: pywin32, opencv-python, numpy
#
# Place in your Webots controllers folder and point Robot.controller to it.
# Make sure Python side creates named-pipe servers:
#   STATE_PIPE  = r"\\.\pipe\webots_state"   (Python reads -> Webots writes)
#   ACTION_PIPE = r"\\.\pipe\webots_action"  (Python writes -> Webots reads)
#

import os
import sys
import time
import json
import csv
import math
from pathlib import Path

import numpy as np
import cv2

# Named-pipe imports (pywin32)
if os.name != "nt":
    raise RuntimeError("This controller is written for Windows named pipes (pywin32).")

try:
    import win32file
    import pywintypes
except Exception as e:
    raise RuntimeError("pywin32 (win32file) is required. Install with `pip install pywin32`.") from e

# Webots import
from controller import Supervisor
from datetime import datetime

# -------------------- Named pipe paths --------------------
STATE_PIPE = r"\\.\pipe\webots_state1"    # Webots -> Python (Webots writes states)
ACTION_PIPE = r"\\.\pipe\webots_action1"  # Python -> Webots (Webots reads actions)

# -------------------- CSV logging -------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH = Path(f"C:/temp/controller_steps_{timestamp}.csv") if os.name == "nt" else Path(f"/tmp/controller_steps_{timestamp}.csv")
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

def init_csv():
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "time", "episode", "step",
            "x", "y", "z", "yaw_deg",
            "dx", "dy", "pixel_error",
            "marker_visible", "marker_area",
            "tvec_x", "tvec_y", "tvec_z",
            "horizontal_dist",
            "reward", "r_pixel", "r_horizontal", "r_altitude",
            "bonus_visible", "bonus_success",
            "stage", "stage_name", "termination_reason"
        ])

def append_csv(robot, ep, step, d):
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            robot.getTime(), ep, step,
            d["x"], d["y"], d["z"], d["yaw_deg"],
            d["dx"], d["dy"], d["pixel_error"],
            d["marker_visible"], d["marker_area"],
            d["tvec_x"], d["tvec_y"], d["tvec_z"],
            d["horizontal_dist"],
            d["reward"], d["r_pixel"], d["r_horizontal"], d["r_altitude"],
            d["bonus_visible"], d["bonus_success"],
            d["stage"], d["stage_name"], d["termination_reason"]
        ])

# Initialize CSV
init_csv()

# -------------------- Webots setup ------------------------
robot = Supervisor()
TIME_STEP = int(robot.getBasicTimeStep())

cam = robot.getDevice("camera")
cam.enable(TIME_STEP)

self_node = robot.getSelf()
trans_field = self_node.getField("translation")
rot_field = self_node.getField("rotation")

aruco_box = robot.getFromDef("ARUCO_BOX")
if aruco_box is None:
    print("[ERROR] ARUCO_BOX DEF not found in the scene.")
    raise SystemExit

size_field = aruco_box.getField("size")
MIN_SCALE = 0.05
MAX_SCALE = 1.0

# Camera intrinsics (from Webots camera)
w = cam.getWidth()
h = cam.getHeight()
try:
    hfov = cam.getFov()
except Exception:
    hfov = 1.0472

fx = 0.5 * w / np.tan(hfov / 2)
fy = fx
cx, cy = w / 2, h / 2
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
dist = np.zeros(5, dtype=np.float32)

# ArUco detector
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
# Wider window range → more robust to lighting differences
PARAMS.adaptiveThreshWinSizeMin = 3
PARAMS.adaptiveThreshWinSizeMax = 45
PARAMS.adaptiveThreshWinSizeStep = 5

# Lower threshold constant: allows weak-markers to appear
PARAMS.adaptiveThreshConstant = 5

# --- Perimeter constraints ---
# Smaller min perimeter → detect tiny markers at distance
PARAMS.minMarkerPerimeterRate = 0.015
PARAMS.maxMarkerPerimeterRate = 5.0

# Increase polygon accuracy tolerance (for perspective warp)
PARAMS.polygonalApproxAccuracyRate = 0.02

# --- Corner refinement (very important) ---
PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
PARAMS.cornerRefinementWinSize = 7
PARAMS.cornerRefinementMaxIterations = 40
PARAMS.cornerRefinementMinAccuracy = 0.01

# Reduce required distance between detected markers
PARAMS.minMarkerDistanceRate = 0.01

# Reduce minimal corner separation to catch small detections
PARAMS.minCornerDistanceRate = 0.02

# Closer to image borders allowed
PARAMS.minDistanceToBorder = 2

# --- Error correction / robustness ---
PARAMS.errorCorrectionRate = 0.8  # higher = more tolerant decoding
PARAMS.perspectiveRemoveIgnoredMarginPerCell = 0.3
PARAMS.perspectiveRemovePixelPerCell = 5
detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)
ARUCO_SIZE_M = 0.8

# -------------------- Curriculum --------------------------
CURRIC = [
    {"name": "Stage 1: Very Easy", "min_h": 2, "max_h": 6, "lateral": 1, "target_sr": 0.70},
    {"name": "Stage 2: Easy",      "min_h": 5, "max_h": 10, "lateral": 2, "target_sr": 0.68},
    {"name": "Stage 3: Medium",    "min_h": 8, "max_h": 15, "lateral": 3, "target_sr": 0.65},
    {"name": "Stage 4: Hard",      "min_h": 10, "max_h": 22, "lateral": 5, "target_sr": 0.62},
    {"name": "Stage 5: Expert",    "min_h": 12, "max_h": 30, "lateral": 7, "target_sr": 0.60},
]

current_stage = 0
episode = 0
step_count = 0
success_hist = []
state_version = 0
MAX_EP_STEPS = 2500

def get_stage():
    return CURRIC[current_stage]

# -------------------- Named pipe helpers -------------------
state_out = None   # handle to write states (Webots writes)
action_in = None   # handle to read actions (Webots reads)

def open_pipes():
    global state_out, action_in
    print("[IPC] Connecting to Python named pipes...")
    # Connect to state pipe (write)
    while True:
        try:
            state_out = win32file.CreateFile(
                STATE_PIPE,
                win32file.GENERIC_WRITE,
                0, None, win32file.OPEN_EXISTING, 0, None
            )
            break
        except pywintypes.error:
            time.sleep(0.1)

    # Connect to action pipe (read)
    while True:
        try:
            action_in = win32file.CreateFile(
                ACTION_PIPE,
                win32file.GENERIC_READ,
                0, None, win32file.OPEN_EXISTING, 0, None
            )
            break
        except pywintypes.error:
            time.sleep(0.1)

    print("[IPC] Connected to Python pipes.")


# -------------------- Reset helper -------------------------
def reset_position():
    global step_count
    st = get_stage()
    lat = st["lateral"]
    min_h, max_h = st["min_h"], st["max_h"]

    for attempt in range(20):
        x = float(np.random.uniform(-lat, lat))
        y = float(np.random.uniform(-lat, lat))
        z = float(np.random.uniform(min_h, max_h))
        yaw = float(np.random.uniform(-np.pi, np.pi))

        trans_field.setSFVec3f([x, y, z])
        rot_field.setSFRotation([0, 0, 1, yaw])
        step_count = 0

        # settle frames
        for _ in range(5):
            if robot.step(TIME_STEP) == -1:
                return

        img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and 0 in ids.flatten():
            print(f"[RESET] Stage {current_stage} OK after {attempt+1} tries (pos={x:.2f},{y:.2f},{z:.2f}).")
            return

    # fallback: directly above marker
    z_fallback = max(3.0, min_h)
    trans_field.setSFVec3f([0.0, 0.0, z_fallback])
    rot_field.setSFRotation([0, 0, 1, 0])
    robot.step(TIME_STEP)
    print("[RESET] Fallback used (above marker).")


# -------------------- Metrics & reward --------------------
#old reward_working well for hovering
# def compute_metrics_and_reward():
#     # read camera & detect marker 0
#     img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     corners, ids, _ = detector.detectMarkers(gray)

#     dx = dy = pixel_error = 0.0
#     marker_visible = False
#     marker_area = 0.0
#     tvec = np.zeros(3)

#     if ids is not None and 0 in ids.flatten():
#         idsf = ids.flatten()
#         idx = int(np.where(idsf == 0)[0][0])
#         pts = corners[idx][0].astype(np.float32)
#         center = pts.mean(axis=0)
#         dx = (center[0] - cx) / cx
#         dy = (center[1] - cy) / cy
#         pixel_error = float(np.sqrt(dx*dx + dy*dy))
#         marker_area = float(cv2.contourArea(pts))
#         # reject tiny/noisy detections
#         if marker_area > 5 and pixel_error < 2.0:
#             marker_visible = True
#             # pose estimate via solvePnP
#             try:
#                 s = ARUCO_SIZE_M
#                 obj_pts = np.array([
#                     [-s/2,  s/2, 0.0],
#                     [ s/2,  s/2, 0.0],
#                     [ s/2, -s/2, 0.0],
#                     [-s/2, -s/2, 0.0]
#                 ], dtype=np.float32)
#                 ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, pts, K, dist)
#                 if ok:
#                     tvec = tvec_sol.flatten()
#             except Exception:
#                 tvec = np.zeros(3)

#     pos = np.array(trans_field.getSFVec3f(), dtype=float)
#     x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
#     yaw = float(rot_field.getSFRotation()[3])
#     yaw_deg = float(np.degrees(yaw))
#     horizontal_dist = float(math.sqrt(x*x + y*y))

#     # marker scaling (OPTION B)
    # if z <= 2.0:
    #     scale = 0.1
    # elif z <= 5.0:
    #     scale = 0.3
    # else:
    #     scale = 1.0
    # scale = min(MAX_SCALE, max(MIN_SCALE, scale))
    # size_field.setSFVec3f([scale, scale, 0.01])

#     # Reward components (smooth)
#     # Normalize pixel error (0..1 ideally)
#     pixel_norm = min(pixel_error / 0.8, 1.0)

#     # Pixel alignment reward (strong)
#     r_pixel = 2.0 * (1.0 - pixel_norm) if marker_visible else -1.0

#     # Horizontal distance (strong)
#     r_horizontal = -0.2 * horizontal_dist

#     # Smooth landing descent reward
#     if marker_visible:
#         # Encourage reducing altitude ONLY when aligned
#         r_altitude = -0.1 * abs(z - 0.3)
#     else:
#         # Encourage descending gently until marker is visible
#         r_altitude = -0.02 * (z - 0.5)

#     # Strong visibility bonus
#     bonus_visible = 2.0 if marker_visible else 0.0

#     # Success condition (much easier)
#     success_cond = (
#         marker_visible and
#         pixel_error < 0.12 and
#         horizontal_dist < 0.25 and
#         z < 0.25
#     )

#     bonus_success = 25.0 if success_cond else 0.0

#     # Total reward
#     reward = r_pixel + r_horizontal + r_altitude + bonus_visible + bonus_success
#     metrics = {
#         "dx": float(dx),
#         "dy": float(dy),
#         "z": float(z),
#         "marker_visible": bool(marker_visible),
#         "marker_area": float(marker_area),
#         "pixel_error": float(pixel_error),
#         "tvec": tvec.astype(float).tolist(),
#         "x": float(x),
#         "y": float(y),
#         "yaw_deg": float(yaw_deg),
#         "horizontal_dist": float(horizontal_dist),
#         "r_pixel": float(r_pixel),
#         "r_horizontal": float(r_horizontal),
#         "r_altitude": float(r_altitude),
#         "bonus_visible": float(bonus_visible),
#         "bonus_success": float(bonus_success),
#         "stage_name": get_stage()["name"],
#         "success_cond": bool(success_cond),
#     }

#     return float(reward), metrics

def compute_metrics_and_reward():
    # ------------------- CAMERA + MARKER -------------------
    img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    dx = dy = pixel_error = 0.0
    marker_visible = False
    marker_area = 0.0
    tvec = np.zeros(3)

    if ids is not None and 0 in ids.flatten():
        idsf = ids.flatten()
        idx = int(np.where(idsf == 0)[0][0])
        pts = corners[idx][0].astype(np.float32)

        center = pts.mean(axis=0)
        dx = (center[0] - cx) / cx
        dy = (center[1] - cy) / cy
        pixel_error = float(np.sqrt(dx*dx + dy*dy))

        marker_area = float(cv2.contourArea(pts))
        if z <= 2.0:
            scale = 0.2
        elif z <= 5.0:
            scale = 0.3
        else:
            scale = 1.0
        scale = min(MAX_SCALE, max(MIN_SCALE, scale))
        size_field.setSFVec3f([scale, scale, 0.01])
        if marker_area > 5 and pixel_error < 2.0:
            marker_visible = True
            try:
                s = ARUCO_SIZE_M
                obj_pts = np.array([
                    [-s/2,  s/2, 0.0],
                    [ s/2,  s/2, 0.0],
                    [ s/2, -s/2, 0.0],
                    [-s/2, -s/2, 0.0]
                ], dtype=np.float32)
                ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, pts, K, dist)
                if ok:
                    tvec = tvec_sol.flatten()
            except:
                tvec = np.zeros(3)

    # ------------------- DRONE POSE -------------------
    pos = np.array(trans_field.getSFVec3f(), dtype=float)
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    yaw = float(rot_field.getSFRotation()[3])
    yaw_deg = float(np.degrees(yaw))

    horizontal_dist = float(math.sqrt(x*x + y*y))

    # ------------------- NORMALIZED MEASURES -------------------
    pixel_norm = min(pixel_error / 0.8, 1.0)

    # ------------------- SUCCESS RATE WINDOW -------------------
    recent = success_hist[-800:] if len(success_hist) >= 20 else success_hist
    sr = float(np.mean(recent)) if recent else 0.0

    # ------------------- PHASE SELECTION -------------------
    # Phase 1 → Phase 2 → Phase 3 (auto-tightening)
    if sr < 0.05:
        PHASE = 1
    elif sr < 0.10:
        PHASE = 2
    else:
        PHASE = 3

    # ------------------- REWARD COMPUTATION -------------------
    if PHASE == 1:
        # ---------------------------------- PHASE 1 (Your original shaping)
        r_pixel = 2.0 * (1.0 - pixel_norm) if marker_visible else -1.0
        r_horizontal = -0.2 * horizontal_dist
        r_altitude = -0.1 * abs(z - 0.30) if marker_visible else -0.02 * (z - 0.5)
        bonus_visible = 2.0 if marker_visible else 0.0

        success_cond = (
            marker_visible and
            pixel_error < 0.12 and
            horizontal_dist < 0.25 and
            z < 0.25
        )
        bonus_success = 25.0 if success_cond else 0.0

    elif PHASE == 2:
        # ---------------------------------- PHASE 2 (Moderate tightening)
        r_pixel = 2.5 * (1.0 - pixel_norm) if marker_visible else -1.2
        r_horizontal = -0.25 * horizontal_dist
        r_altitude = -0.12 * abs(z - 0.22) if marker_visible else -0.03 * (z - 0.5)
        bonus_visible = 3.0 if marker_visible else 0.0

        success_cond = (
            marker_visible and
            pixel_error < 0.08 and
            horizontal_dist < 0.20 and
            z < 0.22
        )
        bonus_success = 40.0 if success_cond else 0.0

    else:
        # ---------------------------------- PHASE 3 (Precision landing)
        r_pixel = 3.0 * (1.0 - pixel_norm) if marker_visible else -1.5
        r_horizontal = -0.30 * horizontal_dist
        r_altitude = -0.15 * abs(z - 0.15) if marker_visible else -0.04 * (z - 0.5)
        bonus_visible = 4.0 if marker_visible else 0.0

        success_cond = (
            marker_visible and
            pixel_error < 0.05 and
            horizontal_dist < 0.10 and
            z < 0.15
        )
        bonus_success = 60.0 if success_cond else 0.0

    # ------------------- TOTAL REWARD -------------------
    reward = r_pixel + r_horizontal + r_altitude + bonus_visible + bonus_success

    # ------------------- OUTPUT METRICS -------------------
    metrics = {
        "dx": float(dx),
        "dy": float(dy),
        "z": float(z),
        "marker_visible": bool(marker_visible),
        "marker_area": float(marker_area),
        "pixel_error": float(pixel_error),
        "tvec": tvec.astype(float).tolist(),
        "x": float(x),
        "y": float(y),
        "yaw_deg": float(yaw_deg),
        "horizontal_dist": float(horizontal_dist),
        "r_pixel": float(r_pixel),
        "r_horizontal": float(r_horizontal),
        "r_altitude": float(r_altitude),
        "bonus_visible": float(bonus_visible),
        "bonus_success": float(bonus_success),
        "stage_name": get_stage()["name"],
        "success_cond": bool(success_cond),
        "phase": PHASE
    }

    return float(reward), metrics


# --------------- Start-up: reset & open pipes & send initial state --------------
reset_position()
open_pipes()

state_version = 0
episode = 0
step_count = 0

reward0, m0 = compute_metrics_and_reward()
initial_state = {
    "state_version": int(state_version),
    "obs": [float(m0["dx"]), float(m0["dy"]), float(m0["z"]), float(m0["marker_visible"])],
    "reward": 0.0,
    "done": False,
    "success": False,
    "episode": int(episode),
    "step": int(step_count),
    "stage": int(current_stage),
    "stage_name": m0["stage_name"],
    "termination_reason": "initial",
    "reward_components": {
        "pixel": 0.0, "horizontal": 0.0, "altitude": 0.0,
        "bonus_visible": 0.0, "bonus_success": 0.0
    }
}

# send initial state (blocking write)
try:
    win32file.WriteFile(state_out, (json.dumps(initial_state) + "\n").encode("utf-8"))
    print("[IPC] Initial state (state_version=0) sent to Python.")
except Exception as e:
    print("[IPC] Failed to write initial state:", e)
    raise

# ------------------------- Main synchronized loop ----------------------------
print("[Controller] Entering synchronized loop (waiting for actions)...")
while True:
    # 1) Block until Python sends action (ReadFile blocks)
    try:
        hr, raw = win32file.ReadFile(action_in, 65536)
        if raw is None:
            action_vec = np.zeros(3, dtype=float)
        else:
            text = raw.decode(errors="ignore").strip()
            if not text:
                action_vec = np.zeros(3, dtype=float)
            else:
                try:
                    data = json.loads(text)
                    arr = data.get("action", [0.0, 0.0, 0.0])
                    action_vec = np.array(arr, dtype=float)
                except Exception:
                    action_vec = np.zeros(3, dtype=float)
    except Exception as e:
        # Read error -> assume no action
        print("[IPC] ReadFile error:", e)
        action_vec = np.zeros(3, dtype=float)

    # 2) Apply action (clip)
    pos = np.array(trans_field.getSFVec3f(), dtype=float)
    action_vec = np.clip(action_vec, -1.0, 1.0)

    # movement_scale: OPTION A
    z_curr = float(pos[2])
    movement_scale = 0.04 + 0.02 * math.tanh(z_curr / 10.0)  # faster at high altitude
    new_pos = pos + action_vec * movement_scale
    new_pos[2] = max(0.05, new_pos[2])  # don't go below ground

    # safety bounds
    out_of_bounds = (
        abs(new_pos[0]) > 50.0 or
        abs(new_pos[1]) > 50.0 or
        new_pos[2] > 45.0
    )

    trans_field.setSFVec3f([float(new_pos[0]), float(new_pos[1]), float(new_pos[2])])

    # 3) Step simulation
    if robot.step(TIME_STEP) == -1:
        print("[Controller] Simulation ended by Webots.")
        break

    step_count += 1
    state_version += 1

    # 4) Compute metrics & reward after step
    reward, metrics = compute_metrics_and_reward()

    # termination logic
    done = False
    success = False
    term = "ongoing"

    if metrics["success_cond"]:
        done = True
        success = True
        term = "success"
    if metrics["z"] < 0.05:
        done = True
        success = False
        term = "ground"
    if out_of_bounds:
        done = True
        success = False
        term = "bounds"
    if step_count >= MAX_EP_STEPS:
        done = True
        success = False
        term = "timeout"

    # 5) CSV logging
    append_csv(robot, episode, step_count, {
        "x": metrics["x"], "y": metrics["y"], "z": metrics["z"],
        "yaw_deg": metrics["yaw_deg"],
        "dx": metrics["dx"], "dy": metrics["dy"],
        "pixel_error": metrics["pixel_error"],
        "marker_visible": int(metrics["marker_visible"]),
        "marker_area": metrics["marker_area"],
        "tvec_x": float(metrics["tvec"][0]) if len(metrics["tvec"])>0 else 0.0,
        "tvec_y": float(metrics["tvec"][1]) if len(metrics["tvec"])>1 else 0.0,
        "tvec_z": float(metrics["tvec"][2]) if len(metrics["tvec"])>2 else 0.0,
        "horizontal_dist": metrics["horizontal_dist"],
        "reward": reward,
        "r_pixel": metrics["r_pixel"],
        "r_horizontal": metrics["r_horizontal"],
        "r_altitude": metrics["r_altitude"],
        "bonus_visible": metrics["bonus_visible"],
        "bonus_success": metrics["bonus_success"],
        "stage": current_stage,
        "stage_name": metrics["stage_name"],
        "termination_reason": term
    })

    # 6) Send new state S_{t+1}
    state_msg = {
        "state_version": int(state_version),
        "obs": [float(metrics["dx"]), float(metrics["dy"]), float(metrics["z"]), float(metrics["marker_visible"])],
        "reward": float(reward),
        "done": bool(done),
        "success": bool(success),
        "episode": int(episode),
        "step": int(step_count),
        "stage": int(current_stage),
        "stage_name": metrics["stage_name"],
        "termination_reason": term,
        "reward_components": {
            "pixel": float(metrics["r_pixel"]),
            "horizontal": float(metrics["r_horizontal"]),
            "altitude": float(metrics["r_altitude"]),
            "bonus_visible": float(metrics["bonus_visible"]),
            "bonus_success": float(metrics["bonus_success"])
        }
    }

    try:
        win32file.WriteFile(state_out, (json.dumps(state_msg) + "\n").encode("utf-8"))
    except Exception as e:
        print("[IPC] Failed to write state:", e)

    # 7) If done: update curriculum, reset, send new initial state
    # --------------------------------------------------------
    # 7) Episode end + curriculum + next initial
    # --------------------------------------------------------
    if done:
        print(f"[EP {episode}] {term} | steps={step_count} | success={success}")
        success_hist.append(1 if success else 0)

        # --------- Curriculum scoring ----------
        recent = success_hist[-60:] if len(success_hist) >= 10 else success_hist
        sr = float(np.mean(recent)) if recent else 0.0

        up_target   = CURRIC[current_stage]["target_sr"]
        down_target = up_target * 0.5

        if sr >= up_target and current_stage < len(CURRIC) - 1:
            current_stage += 1
            print(f"[CURRICULUM] ↑ Stage {current_stage} ({get_stage()['name']})")
        elif sr <= down_target and current_stage > 0:
            current_stage -= 1
            print(f"[CURRICULUM] ↓ Stage {current_stage} ({get_stage()['name']})")

        # --------- Increment episode AFTER evaluation ----------
        episode += 1
        step_count = 0

        # --------- Proper reset sequence ----------
        reset_position()

        # IMPORTANT: let camera/aruco stabilize
        for _ in range(3):
            if robot.step(TIME_STEP) == -1:
                break

        # --------- Compute NEW initial state ----------
        state_version += 1
        r2, m2 = compute_metrics_and_reward()

        init2 = {
            "state_version": int(state_version),
            "obs": [float(m2["dx"]), float(m2["dy"]), float(m2["z"]), float(m2["marker_visible"])],
            "reward": 0.0,
            "done": False,
            "success": False,
            "episode": int(episode),
            "step": 0,
            "stage": int(current_stage),
            "stage_name": get_stage()["name"],
            "termination_reason": "initial",
            "reward_components": {
                "pixel": 0.0,
                "horizontal": 0.0,
                "altitude": 0.0,
                "bonus_visible": 0.0,
                "bonus_success": 0.0,
            }
        }

        # --------- Send to Python (must be flushed) ----------
        win32file.WriteFile(state_out, (json.dumps(init2) + "\n").encode())
        print(f"[IPC] Sent new initial state for EP {episode}: {init2['obs']}")


# End of controller


# """
# simple_controller.py — Webots Supervisor (Named Pipes, Synchronized)

# Synchronized protocol:

# Startup:
#   - Webots resets the drone to a random curriculum spawn.
#   - Computes initial state S0 from current sensors.
#   - Sends S0 (state_version = 0) to Python.

# Per step:
#   1) Python sends action A_t.
#   2) Controller applies A_t to current pose.
#   3) Controller calls robot.step(TIME_STEP).
#   4) Controller computes S_{t+1}, reward, done, success, etc.
#   5) Increments state_version and sends S_{t+1}.

# On done:
#   - The last state S_done is sent with done = True.
#   - Curriculum updated.
#   - New episode: reset_position(), step a few times for sensor settle.
#   - Compute new S0_next, increment state_version, send S0_next with reward=0.
# """

# from controller import Supervisor
# import numpy as np
# import cv2
# import json
# import csv
# import time
# import win32file
# import win32pipe
# import pywintypes

# # ============================================================
# # Named pipes (client)
# # ============================================================
# STATE_PIPE  = r"\\.\pipe\webots_state"   # Webots -> Python
# ACTION_PIPE = r"\\.\pipe\webots_action"  # Python -> Webots

# state_out = None  # handle for writing states
# action_in = None  # handle for reading actions


# def open_pipes():
#     """Connect to Python's named pipes (Python is the server)."""
#     global state_out, action_in

#     print("[IPC] Webots connecting to Python pipes...")

#     # Connect to STATE_PIPE (write-only from Webots)
#     while True:
#         try:
#             state_out = win32file.CreateFile(
#                 STATE_PIPE,
#                 win32file.GENERIC_WRITE,
#                 0, None,
#                 win32file.OPEN_EXISTING,
#                 0, None
#             )
#             break
#         except pywintypes.error:
#             time.sleep(0.2)

#     # Connect to ACTION_PIPE (read-only from Webots)
#     while True:
#         try:
#             action_in = win32file.CreateFile(
#                 ACTION_PIPE,
#                 win32file.GENERIC_READ,
#                 0, None,
#                 win32file.OPEN_EXISTING,
#                 0, None
#             )
#             break
#         except pywintypes.error:
#             time.sleep(0.2)

#     print("[IPC] Webots connected to Python.")


# # ============================================================
# # CSV logging
# # ============================================================
# CSV_PATH = "controller_steps.csv"


# def init_csv():
#     with open(CSV_PATH, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             "time", "episode", "step",
#             "x", "y", "z",
#             "yaw_deg",
#             "dx", "dy", "pixel_error",
#             "marker_visible", "marker_area",
#             "tvec_x", "tvec_y", "tvec_z",
#             "horizontal_dist",
#             "reward", "r_pixel", "r_horizontal", "r_altitude",
#             "bonus_visible", "bonus_success",
#             "stage", "stage_name", "termination_reason"
#         ])


# def append_csv(robot, ep, step, d):
#     with open(CSV_PATH, "a", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             robot.getTime(), ep, step,
#             d["x"], d["y"], d["z"],
#             d["yaw_deg"],
#             d["dx"], d["dy"], d["pixel_error"],
#             d["marker_visible"], d["marker_area"],
#             d["tvec_x"], d["tvec_y"], d["tvec_z"],
#             d["horizontal_dist"],
#             d["reward"], d["r_pixel"], d["r_horizontal"], d["r_altitude"],
#             d["bonus_visible"], d["bonus_success"],
#             d["stage"], d["stage_name"], d["termination_reason"]
#         ])


# # ============================================================
# # Webots setup
# # ============================================================
# init_csv()

# robot = Supervisor()
# TIME_STEP = int(robot.getBasicTimeStep())

# cam = robot.getDevice("camera")
# cam.enable(TIME_STEP)

# self_node   = robot.getSelf()
# trans_field = self_node.getField("translation")
# rot_field   = self_node.getField("rotation")

# aruco_box = robot.getFromDef("ARUCO_BOX")
# if aruco_box is None:
#     print("[ERROR] ARUCO_BOX DEF not found.")
#     raise SystemExit

# size_field = aruco_box.getField("size")
# MIN_SCALE = 0.05
# MAX_SCALE = 1.0

# # Camera intrinsics
# w = cam.getWidth()
# h = cam.getHeight()
# try:
#     hfov = cam.getFov()
# except Exception:
#     hfov = 1.0472  # ~60°

# fx = 0.5 * w / np.tan(hfov / 2)
# fy = fx
# cx, cy = w / 2, h / 2

# K = np.array([[fx, 0, cx],
#               [0, fy, cy],
#               [0,  0,  1]], dtype=np.float32)
# dist = np.zeros(5, dtype=np.float32)

# # ArUco
# ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
# PARAMS       = cv2.aruco.DetectorParameters()
# detector     = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)
# ARUCO_SIZE_M = 0.8

# # Curriculum
# CURRIC = [
#     {"name": "Stage 1: Very Easy", "min_h": 2,  "max_h": 6,  "lateral": 1, "target_sr": 0.70},
#     {"name": "Stage 2: Easy",      "min_h": 5,  "max_h": 10, "lateral": 2, "target_sr": 0.68},
#     {"name": "Stage 3: Medium",    "min_h": 8,  "max_h": 15, "lateral": 3, "target_sr": 0.65},
#     {"name": "Stage 4: Hard",      "min_h": 10, "max_h": 22, "lateral": 5, "target_sr": 0.62},
#     {"name": "Stage 5: Expert",    "min_h": 12, "max_h": 30, "lateral": 7, "target_sr": 0.60},
# ]

# current_stage = 0
# episode       = 0
# step_count    = 0
# success_hist  = []
# state_version = 0  # increments every time we send a state
# MAX_EP_STEPS  = 2500


# def get_stage():
#     return CURRIC[current_stage]


# # ============================================================
# # Reset helper
# # ============================================================
# def reset_position():
#     """Reset drone to random pose in current stage where marker is visible."""
#     global step_count

#     st = get_stage()
#     lat = st["lateral"]
#     min_h, max_h = st["min_h"], st["max_h"]

#     for attempt in range(20):
#         x = np.random.uniform(-lat, lat)
#         y = np.random.uniform(-lat, lat)
#         z = np.random.uniform(min_h, max_h)
#         yaw = np.random.uniform(-np.pi, np.pi)

#         trans_field.setSFVec3f([x, y, z])
#         rot_field.setSFRotation([0, 0, 1, yaw])
#         step_count = 0

#         # Let sensors settle a bit
#         for _ in range(5):
#             if robot.step(TIME_STEP) == -1:
#                 return

#         frame = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#         gray  = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
#         corners, ids, _ = detector.detectMarkers(gray)
#         if ids is not None and 0 in ids.flatten():
#             print(f"[RESET] Marker visible at Stage {current_stage} after {attempt+1} tries.")
#             return

#     # Fallback if no visible marker
#     z_fallback = max(3.0, min_h)
#     trans_field.setSFVec3f([0.0, 0.0, z_fallback])
#     rot_field.setSFRotation([0, 0, 1, 0])
#     robot.step(TIME_STEP)
#     print("[RESET] Using fallback position.")


# # ============================================================
# # Compute metrics + reward for current frame
# # ============================================================
# def compute_metrics_and_reward():
#     """
#     Uses current camera + pose to compute:
#     - metrics: dx, dy, z, visible, pixel_error, horizontal_dist, etc
#     - reward components
#     (but NOT bounds/timeout termination)
#     """
#     frame = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#     gray  = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
#     corners, ids, _ = detector.detectMarkers(gray)

#     dx = dy = pixel_error = 0.0
#     marker_visible = False
#     marker_area = 0.0
#     tvec = np.zeros(3)

#     if ids is not None and 0 in ids.flatten():
#         ids_f = ids.flatten()
#         idx = int(np.where(ids_f == 0)[0][0])
#         pts = corners[idx][0]
#         center = pts.mean(axis=0)
#         dx = (center[0] - cx) / cx
#         dy = (center[1] - cy) / cy
#         pixel_error = float(np.sqrt(dx * dx + dy * dy))
#         marker_area = float(cv2.contourArea(pts))
#         marker_visible = marker_area > 5 and pixel_error < 2.0

#         if marker_visible:
#             try:
#                 img_pts = pts.astype(np.float32)
#                 s = ARUCO_SIZE_M
#                 obj_pts = np.array([
#                     [-s/2,  s/2, 0],
#                     [ s/2,  s/2, 0],
#                     [ s/2, -s/2, 0],
#                     [-s/2, -s/2, 0],
#                 ], dtype=np.float32)
#                 ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist)
#                 if ok:
#                     tvec = tvec_sol.flatten()
#             except Exception:
#                 tvec = np.zeros(3)

#     pos = np.array(trans_field.getSFVec3f())
#     x, y, z = pos

#     yaw = rot_field.getSFRotation()[3]
#     yaw_deg = float(np.degrees(yaw))
#     horizontal_dist = float(np.sqrt(x * x + y * y))
#     st = get_stage()

#     # Marker scaling for visualization
#     if z <= 2:
#         scale = 0.1
#     elif z <= 5:
#         scale = 0.3
#     else:
#         scale = 1.0
#     scale = min(MAX_SCALE, max(MIN_SCALE, scale))
#     size_field.setSFVec3f([scale, scale, 0.01])

#     # Reward components
#     r_pixel      = -1.0 * pixel_error
#     r_horizontal = -0.05 * horizontal_dist
#     r_altitude   = -0.02 * abs(z - 0.2)
#     bonus_visible = 0.5 if marker_visible else 0.0

#     # success bonus based on slightly relaxed threshold
#     success_cond = marker_visible and pixel_error < 0.06 and z < 0.18
#     bonus_success = 10.0 if success_cond else 0.0

#     reward = r_pixel + r_horizontal + r_altitude + bonus_visible + bonus_success

#     metrics = {
#         "dx": dx,
#         "dy": dy,
#         "z": z,
#         "marker_visible": marker_visible,
#         "marker_area": marker_area,
#         "pixel_error": pixel_error,
#         "tvec": tvec,
#         "x": x,
#         "y": y,
#         "yaw_deg": yaw_deg,
#         "horizontal_dist": horizontal_dist,
#         "r_pixel": r_pixel,
#         "r_horizontal": r_horizontal,
#         "r_altitude": r_altitude,
#         "bonus_visible": bonus_visible,
#         "bonus_success": bonus_success,
#         "stage_name": st["name"],
#         "success_cond": success_cond,  # for termination
#     }

#     return reward, metrics


# # ============================================================
# # Startup: reset & send initial state
# # ============================================================
# reset_position()
# open_pipes()

# state_version = 0
# episode = 0
# step_count = 0

# reward0, m0 = compute_metrics_and_reward()
# initial_state = {
#     "state_version": int(state_version),
#     "obs": [float(m0["dx"]), float(m0["dy"]), float(m0["z"]), float(m0["marker_visible"])],
#     "reward": 0.0,
#     "done": False,
#     "success": False,
#     "episode": int(episode),
#     "step": int(step_count),
#     "stage": int(current_stage),
#     "stage_name": m0["stage_name"],
#     "termination_reason": "initial",
#     "reward_components": {
#         "pixel": 0.0,
#         "horizontal": 0.0,
#         "altitude": 0.0,
#         "bonus_visible": 0.0,
#         "bonus_success": 0.0,
#     }
# }
# win32file.WriteFile(state_out, (json.dumps(initial_state) + "\n").encode())
# print("[IPC] Initial state sent to Python.")


# # ============================================================
# # MAIN LOOP — strictly: Action_t -> Step -> State_{t+1}
# # ============================================================
# while True:
#     # --------------------------------------------------------
#     # 1) Block until Python sends action A_t
#     # --------------------------------------------------------
#     try:
#         hr, raw = win32file.ReadFile(action_in, 65536)
#         line = raw.decode(errors="ignore").strip()
#         if line:
#             data = json.loads(line)
#             arr = data.get("action", [0.0, 0.0, 0.0])
#             action_vec = np.array(arr, dtype=float)
#         else:
#             action_vec = np.zeros(3, dtype=float)
#     except Exception:
#         action_vec = np.zeros(3, dtype=float)

#     # --------------------------------------------------------
#     # 2) Apply action
#     # --------------------------------------------------------
#     pos = np.array(trans_field.getSFVec3f())
#     action_vec = np.clip(action_vec, -1.0, 1.0)

#     # altitude-aware movement scale
#     movement_scale = 0.03 * (0.3 + 0.7 * np.exp(-0.1 * pos[2]))
#     new_pos = pos + action_vec * movement_scale
#     new_pos[2] = max(0.05, new_pos[2])

#     out_of_bounds = (
#         abs(new_pos[0]) > 30.0 or
#         abs(new_pos[1]) > 30.0 or
#         new_pos[2] > 35.0
#     )

#     trans_field.setSFVec3f(new_pos.tolist())

#     # --------------------------------------------------------
#     # 3) Step simulation
#     # --------------------------------------------------------
#     if robot.step(TIME_STEP) == -1:
#         print("[Controller] Simulation ended.")
#         break

#     step_count += 1
#     state_version += 1

#     # --------------------------------------------------------
#     # 4) Compute metrics & reward
#     # --------------------------------------------------------
#     reward, m = compute_metrics_and_reward()

#     # Termination logic
#     done = False
#     success = False
#     term = "ongoing"

#     # primary success condition
#     if m["success_cond"]:
#         done = True
#         success = True
#         term = "success"

#     # ground contact
#     if m["z"] < 0.05:
#         done = True
#         success = False
#         term = "ground"

#     # out-of-bounds override
#     if out_of_bounds:
#         done = True
#         success = False
#         term = "bounds"

#     # timeout
#     if step_count >= MAX_EP_STEPS:
#         done = True
#         success = False
#         term = "timeout"

#     # --------------------------------------------------------
#     # 5) CSV logging
#     # --------------------------------------------------------
#     append_csv(robot, episode, step_count, {
#         "x": m["x"], "y": m["y"], "z": m["z"],
#         "yaw_deg": m["yaw_deg"],
#         "dx": m["dx"], "dy": m["dy"],
#         "pixel_error": m["pixel_error"],
#         "marker_visible": int(m["marker_visible"]),
#         "marker_area": m["marker_area"],
#         "tvec_x": float(m["tvec"][0]),
#         "tvec_y": float(m["tvec"][1]),
#         "tvec_z": float(m["tvec"][2]),
#         "horizontal_dist": m["horizontal_dist"],
#         "reward": reward,
#         "r_pixel": m["r_pixel"],
#         "r_horizontal": m["r_horizontal"],
#         "r_altitude": m["r_altitude"],
#         "bonus_visible": m["bonus_visible"],
#         "bonus_success": m["bonus_success"],
#         "stage": current_stage,
#         "stage_name": m["stage_name"],
#         "termination_reason": term
#     })

#     # --------------------------------------------------------
#     # 6) Send new state S_{t+1}
#     # --------------------------------------------------------
#     state_msg = {
#         "state_version": int(state_version),
#         "obs": [float(m["dx"]), float(m["dy"]), float(m["z"]), float(m["marker_visible"])],
#         "reward": float(reward),
#         "done": bool(done),
#         "success": bool(success),
#         "episode": int(episode),
#         "step": int(step_count),
#         "stage": int(current_stage),
#         "stage_name": m["stage_name"],
#         "termination_reason": term,
#         "reward_components": {
#             "pixel": float(m["r_pixel"]),
#             "horizontal": float(m["r_horizontal"]),
#             "altitude": float(m["r_altitude"]),
#             "bonus_visible": float(m["bonus_visible"]),
#             "bonus_success": float(m["bonus_success"]),
#         }
#     }
#     win32file.WriteFile(state_out, (json.dumps(state_msg) + "\n").encode())

#     # --------------------------------------------------------
#     # 7) Episode end + curriculum + next initial
#     # --------------------------------------------------------
#     if done:
#         print(f"[EP {episode}] {term} | steps={step_count} | success={success}")
#         success_hist.append(1 if success else 0)

#         # curriculum logic
#         recent = success_hist[-60:] if len(success_hist) >= 10 else success_hist
#         sr = float(np.mean(recent)) if recent else 0.0

#         up_target   = CURRIC[current_stage]["target_sr"]
#         down_target = up_target * 0.5

#         if sr >= up_target and current_stage < len(CURRIC) - 1:
#             current_stage += 1
#             print(f"[CURRICULUM] ↑ Stage {current_stage} ({get_stage()['name']})")
#         elif sr <= down_target and current_stage > 0:
#             current_stage -= 1
#             print(f"[CURRICULUM] ↓ Stage {current_stage} ({get_stage()['name']})")

#         # new episode
#         episode += 1
#         step_count = 0

#         reset_position()

#         # compute and send NEW initial state
#         state_version += 1
#         r2, m2 = compute_metrics_and_reward()
#         init2 = {
#             "state_version": int(state_version),
#             "obs": [float(m2["dx"]), float(m2["dy"]), float(m2["z"]), float(m2["marker_visible"])],
#             "reward": 0.0,
#             "done": False,
#             "success": False,
#             "episode": int(episode),
#             "step": 0,
#             "stage": int(current_stage),
#             "stage_name": get_stage()["name"],
#             "termination_reason": "initial",
#             "reward_components": {
#                 "pixel": 0.0,
#                 "horizontal": 0.0,
#                 "altitude": 0.0,
#                 "bonus_visible": 0.0,
#                 "bonus_success": 0.0,
#             }
#         }
#         win32file.WriteFile(state_out, (json.dumps(init2) + "\n").encode())
#         print(f"[IPC] Sent initial state for new episode {episode}.")


# """
# simple_controller.py  (Option A – single Webots, maximally stable)

# - ArUco ID 0 detection (DICT_4X4_50)
# - Observation: [dx, dy, altitude_z, visible]
# - JSON IPC: C:/temp/webots_state.json / webots_action.json / webots_curriculum.json
# - Curriculum up to 30 m, lateral ±7 m (with hysteresis: can go up and down)
# - Smooth, altitude-aware movement + safety bounds
# - CSV logging of all steps
# - Reward components exported for TensorBoard:
#     pixel, horizontal, altitude, bonus_visible, bonus_success
# - state_version for synchronized stepping with Python env
# """

# from controller import Supervisor
# import numpy as np
# import cv2
# import json
# import csv
# import os
# import time
# import shutil
# from pathlib import Path

# # ============================================================
# # PATHS (single environment, Windows-safe)
# # ============================================================
# if os.name == "nt":
#     # e.g. C:\Users\webots\AppData\Local\webots_ipc
#     BASE = Path(os.environ["LOCALAPPDATA"]) / "webots_ipc"
# else:
#     # e.g. /tmp/webots_ipc
#     BASE = Path("/tmp") / "webots_ipc"

# BASE.mkdir(parents=True, exist_ok=True)

# STATE_JSON  = BASE / "webots_state.json"
# ACTION_JSON = BASE / "webots_action.json"
# CURRIC_JSON = BASE / "webots_curriculum.json"
# STEP_CSV    = BASE / "controller_steps.csv"

# BASE.mkdir(exist_ok=True)

# STATE_JSON  = BASE / "webots_state.json"
# ACTION_JSON = BASE / "webots_action.json"
# CURRIC_JSON = BASE / "webots_curriculum.json"
# STEP_CSV    = BASE / "controller_steps.csv"


# # ============================================================
# # JSON I/O
# # ============================================================
# def json_write(path: Path, data):
#     """Write JSON with temp + copy (Windows-safe, no os.replace)."""
#     tmp = path.with_suffix(".tmp")
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     for _ in range(20):
#         try:
#             shutil.copyfile(tmp, path)
#             return
#         except PermissionError:
#             time.sleep(0.005)


# def json_read(path: Path):
#     """Read JSON safely, tolerant to partial writes."""
#     if not path.exists():
#         return None
#     for _ in range(6):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.005)
#         except Exception:
#             return None
#     return None


# # ============================================================
# # CSV LOGGING
# # ============================================================
# def init_csv():
#     with open(STEP_CSV, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             "time", "episode", "step",
#             "x", "y", "z",
#             "yaw_deg",
#             "dx", "dy", "pixel_error",
#             "marker_visible", "marker_area",
#             "tvec_x", "tvec_y", "tvec_z",
#             "horizontal_dist",
#             "reward", "r_pixel", "r_horizontal", "r_altitude",
#             "bonus_visible", "bonus_success",
#             "stage", "stage_name", "termination_reason"
#         ])


# def append_csv(robot, ep, step, d):
#     with open(STEP_CSV, "a", newline="") as f:
#         w = csv.writer(f)
#         w.writerow([
#             robot.getTime(), ep, step,
#             d["x"], d["y"], d["z"],
#             d["yaw_deg"],
#             d["dx"], d["dy"], d["pixel_error"],
#             d["marker_visible"], d["marker_area"],
#             d["tvec_x"], d["tvec_y"], d["tvec_z"],
#             d["horizontal_dist"],
#             d["reward"], d["r_pixel"], d["r_horizontal"], d["r_altitude"],
#             d["bonus_visible"], d["bonus_success"],
#             d["stage"], d["stage_name"], d["termination_reason"]
#         ])


# init_csv()


# # ============================================================
# # SUPERVISOR + DEVICES
# # ============================================================
# robot = Supervisor()
# TIME_STEP = int(robot.getBasicTimeStep())

# cam = robot.getDevice("camera")
# cam.enable(TIME_STEP)

# self_node   = robot.getSelf()
# trans_field = self_node.getField("translation")
# rot_field   = self_node.getField("rotation")

# aruco_box = robot.getFromDef("ARUCO_BOX")
# if aruco_box is None:
#     print("[ERROR] ARUCO_BOX DEF not found!")
#     raise SystemExit

# size_field = aruco_box.getField("size")
# MIN_SCALE = 0.05
# MAX_SCALE = 1.0

# # Camera intrinsics (1080p from world; read dynamically)
# w = cam.getWidth()
# h = cam.getHeight()
# try:
#     hfov = cam.getFov()
# except:
#     hfov = 1.0472  # ~60°

# fx = 0.5 * w / np.tan(hfov / 2)
# fy = fx
# cx, cy = w / 2, h / 2

# K = np.array([[fx, 0, cx],
#               [0, fy, cy],
#               [0,  0,  1]], dtype=np.float32)
# dist = np.zeros(5, dtype=np.float32)


# # ============================================================
# # ARUCO
# # ============================================================
# ARUCO_SIZE_M = 0.8
# ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
# PARAMS       = cv2.aruco.DetectorParameters()
# detector     = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)


# # ============================================================
# # CURRICULUM (with hysteresis)
# # ============================================================
# CURRIC = [
#     {"name": "Stage 1: Very Easy", "min_h": 2,  "max_h": 6,  "lateral": 1, "target_sr": 0.70},
#     {"name": "Stage 2: Easy",      "min_h": 5,  "max_h": 10, "lateral": 2, "target_sr": 0.68},
#     {"name": "Stage 3: Medium",    "min_h": 8,  "max_h": 15, "lateral": 3, "target_sr": 0.65},
#     {"name": "Stage 4: Hard",      "min_h": 10, "max_h": 22, "lateral": 5, "target_sr": 0.62},
#     {"name": "Stage 5: Expert",    "min_h": 12, "max_h": 30, "lateral": 7, "target_sr": 0.60},
# ]

# current_stage = 0
# episode       = 0
# step_count    = 0
# success_hist  = []
# state_version = 0  # for synchronized stepping


# def get_stage():
#     """Read stage from file if present, else keep local."""
#     global current_stage
#     d = json_read(CURRIC_JSON)
#     if d and "stage" in d:
#         current_stage = int(d["stage"])
#     return CURRIC[current_stage]


# # ============================================================
# # RESET POSITION
# # ============================================================
# def reset_position():
#     """Reset drone to random pos in current stage, ensuring marker is visible."""
#     global step_count
#     MAX_TRIES = 20

#     for attempt in range(MAX_TRIES):
#         st = get_stage()
#         lat = st["lateral"]

#         x = np.random.uniform(-lat, lat)
#         y = np.random.uniform(-lat, lat)
#         z = np.random.uniform(st["min_h"], st["max_h"])
#         yaw = np.random.uniform(-np.pi, np.pi)

#         trans_field.setSFVec3f([x, y, z])
#         rot_field.setSFRotation([0, 0, 1, yaw])

#         step_count = 0

#         # let camera update
#         for _ in range(10):
#             robot.step(TIME_STEP)

#         img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#         gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#         corners, ids, _ = detector.detectMarkers(gray)

#         if ids is not None and 0 in ids.flatten():
#             print(f"[RESET] Stage {current_stage} OK after {attempt+1} tries.")
#             return

#         print(f"[RESET] Attempt {attempt+1}: marker NOT visible")

#     # fallback: directly above marker
#     st = get_stage()
#     z_fallback = max(3.0, st["min_h"])
#     trans_field.setSFVec3f([0.0+np.random.uniform(-1,1), 0.0+np.random.uniform(-0.5,0.5), z_fallback])
#     rot_field.setSFRotation([0, 0, 1, 0])
#     robot.step(TIME_STEP)
#     print("[RESET] WARNING: Fallback position used.")


# reset_position()


# # ============================================================
# # MAIN LOOP
# # ============================================================
# while robot.step(TIME_STEP) != -1:
#     step_count += 1
#     state_version += 1

#     # ----- Camera frame -----
#     img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#     corners, ids, _ = detector.detectMarkers(gray)

#     marker_visible = False
#     dx = dy = pixel_error = 0.0
#     marker_area = 0.0
#     tvec = np.zeros(3)

#     if ids is not None:
#         ids_f = ids.flatten()
#         if 0 in ids_f:
#             idx = int(np.where(ids_f == 0)[0][0])
#             pts = corners[idx][0]
#             marker_visible = True

#             center = pts.mean(axis=0)
#             dx = (center[0] - cx) / cx
#             dy = (center[1] - cy) / cy
#             pixel_error = float(np.sqrt(dx * dx + dy * dy))
#             marker_area = float(cv2.contourArea(pts))

#             # Reject tiny / noisy detections
#             if marker_area < 5 or pixel_error > 2.0:
#                 marker_visible = False

#             if marker_visible:
#                 try:
#                     img_pts = pts.astype(np.float32)
#                     s = ARUCO_SIZE_M
#                     obj_pts = np.array([
#                         [-s/2,  s/2, 0],
#                         [ s/2,  s/2, 0],
#                         [ s/2, -s/2, 0],
#                         [-s/2, -s/2, 0],
#                     ], dtype=np.float32)
#                     ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist)
#                     if ok:
#                         tvec = tvec_sol.flatten()
#                 except Exception:
#                     tvec = np.zeros(3)

#     # ----- Pose -----
#     pos = np.array(trans_field.getSFVec3f())
#     x, y, z = pos  # altitude is z

#     # Marker scale vs altitude (correct ordering)
#     if z <= 2:
#         scale = 0.1
#     elif z <= 5:
#         scale = 0.3
#     else:
#         scale = 1.0
#     scale = min(MAX_SCALE, max(MIN_SCALE, scale))
#     size_field.setSFVec3f([scale, scale, 0.01])

#     yaw = rot_field.getSFRotation()[3]
#     yaw_deg = float(np.degrees(yaw))
#     horizontal_dist = float(np.sqrt(x * x + y * y))
#     st = get_stage()

#     # ========================================================
#     # REWARD (Option A – small gradients)
#     # ========================================================
#     r_pixel      = -1.0 * pixel_error                # alignment
#     r_horizontal = -0.05 * horizontal_dist           # lateral pen
#     r_altitude   = -0.02 * abs(z - 0.2)              # prefer near 0.2 m
#     bonus_visible = 0.5 if marker_visible else 0.0   # mild bonus
#     bonus_success = 0.0

#     if marker_visible and pixel_error < 0.05 and z < 0.2:
#         bonus_success = 10.0                          # smaller success bonus

#     reward = r_pixel + r_horizontal + r_altitude + bonus_visible + bonus_success

#     # ========================================================
#     # TERMINATION
#     # ========================================================
#     done = False
#     success = False
#     term = "ongoing"

#     if marker_visible and pixel_error < 0.05 and z < 0.15:
#         done = True
#         success = True
#         term = "success"
#         success_hist.append(1)

#     elif z < 0.05:
#         done = True
#         term = "ground"
#         success_hist.append(0)

#     elif step_count > 600:
#         done = True
#         term = "timeout"
#         success_hist.append(0)

#     # ========================================================
#     # CSV logging
#     # ========================================================
#     append_csv(robot, episode, step_count, {
#         "x": x, "y": y, "z": z,
#         "yaw_deg": yaw_deg,
#         "dx": dx, "dy": dy,
#         "pixel_error": pixel_error,
#         "marker_visible": int(marker_visible),
#         "marker_area": marker_area,
#         "tvec_x": float(tvec[0]),
#         "tvec_y": float(tvec[1]),
#         "tvec_z": float(tvec[2]),
#         "horizontal_dist": horizontal_dist,
#         "reward": reward,
#         "r_pixel": r_pixel,
#         "r_horizontal": r_horizontal,
#         "r_altitude": r_altitude,
#         "bonus_visible": bonus_visible,
#         "bonus_success": bonus_success,
#         "stage": current_stage,
#         "stage_name": st["name"],
#         "termination_reason": term
#     })

#     # ========================================================
#     # Send state JSON (with reward_components + state_version)
#     # ========================================================
#     json_write(STATE_JSON, {
#         "state_version": int(state_version),
#         "obs": [float(dx), float(dy), float(z), float(marker_visible)],
#         "reward": float(reward),
#         "done": bool(done),
#         "success": bool(success),
#         "episode": int(episode),
#         "step": int(step_count),
#         "stage": int(current_stage),
#         "stage_name": st["name"],
#         "termination_reason": term,
#         "reward_components": {
#             "pixel": float(r_pixel),
#             "horizontal": float(r_horizontal),
#             "altitude": float(r_altitude),
#             "bonus_visible": float(bonus_visible),
#             "bonus_success": float(bonus_success),
#         }
#     })

#     # ========================================================
#     # Read action from Python
#     # ========================================================
#     a = json_read(ACTION_JSON)
#     action_vec = np.zeros(3, dtype=float)

#     if isinstance(a, dict) and "action" in a:
#         try:
#             action_vec = np.array(a["action"], dtype=float)
#         except Exception:
#             action_vec = np.zeros(3, dtype=float)

#     # Clear action file
#     try:
#         with open(ACTION_JSON, "w") as f:
#             f.write("")
#     except Exception:
#         pass

#     # ========================================================
#     # APPLY ACTION – altitude-aware movement (Option A)
#     # ========================================================
#     if not done:
#         # normalize & clip
#         action_vec = np.clip(action_vec, -1.0, 1.0)

#         # smaller moves at high altitude
#         # scale in [0.006, 0.03] roughly for z in [30, 0]
#         movement_scale = 0.03 * (0.3 + 0.7 * np.exp(-0.1 * z))

#         new_pos = pos + action_vec * movement_scale
#         new_pos[2] = max(0.05, new_pos[2])  # min altitude

#         # bounds
#         if (abs(new_pos[0]) > 30.0 or
#             abs(new_pos[1]) > 30.0 or
#             new_pos[2] > 35.0):
#             done = True
#             term = "bounds"
#             success_hist.append(0)
#         else:
#             trans_field.setSFVec3f(new_pos.tolist())

#     # ========================================================
#     # EPISODE END + CURRICULUM HYSTERESIS
#     # ========================================================
#     if done:
#         print(f"[EP {episode}] {term} | steps={step_count} | success={success}")
#         episode += 1

#         # rolling success over last 60 episodes
#         recent = success_hist[-60:] if len(success_hist) >= 10 else success_hist
#         recent_sr = float(np.mean(recent)) if recent else 0.0

#         up_target   = CURRIC[current_stage]["target_sr"]
#         down_target = up_target * 0.5

#         if recent_sr >= up_target and current_stage < len(CURRIC) - 1:
#             current_stage += 1
#             print(f"[CURRICULUM] ↑ Stage {current_stage} ({CURRIC[current_stage]['name']})")
#         elif recent_sr <= down_target and current_stage > 0:
#             current_stage -= 1
#             print(f"[CURRICULUM] ↓ Stage {current_stage} ({CURRIC[current_stage]['name']})")

#         # persist curriculum
#         json_write(CURRIC_JSON, {"stage": current_stage})

#         robot.step(TIME_STEP * 5)
#         reset_position()
