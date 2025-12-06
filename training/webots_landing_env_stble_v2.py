"""
simple_controller.py  (Option A – single Webots, maximally stable)

- ArUco ID 0 detection (DICT_4X4_50)
- Observation: [dx, dy, altitude_z, visible]
- JSON IPC: C:/temp/webots_state.json / webots_action.json / webots_curriculum.json
- Curriculum up to 30 m, lateral ±7 m (with hysteresis: can go up and down)
- Smooth, altitude-aware movement + safety bounds
- CSV logging of all steps
- Reward components exported for TensorBoard:
    pixel, horizontal, altitude, bonus_visible, bonus_success
- state_version for synchronized stepping with Python env
"""

from controller import Supervisor
import numpy as np
import cv2
import json
import csv
import os
import time
import shutil
from pathlib import Path

# ============================================================
# PATHS (single environment)
# ============================================================
if os.name == "nt":
    BASE = Path("C:/temp")
else:
    BASE = Path("/tmp")

BASE.mkdir(exist_ok=True)

STATE_JSON  = BASE / "webots_state.json"
ACTION_JSON = BASE / "webots_action.json"
CURRIC_JSON = BASE / "webots_curriculum.json"
STEP_CSV    = BASE / "controller_steps.csv"


# ============================================================
# JSON I/O
# ============================================================
def json_write(path: Path, data):
    """Write JSON with temp + copy (Windows-safe, no os.replace)."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)

    try:
        if path.exists():
            os.remove(path)
    except:
        pass

    for _ in range(20):
        try:
            shutil.copyfile(tmp, path)
            return
        except PermissionError:
            time.sleep(0.005)


def json_read(path: Path):
    """Read JSON safely, tolerant to partial writes."""
    if not path.exists():
        return None
    for _ in range(6):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            time.sleep(0.005)
        except Exception:
            return None
    return None


# ============================================================
# CSV LOGGING
# ============================================================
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
            "reward", "r_pixel", "r_horizontal", "r_altitude",
            "bonus_visible", "bonus_success",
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
            d["reward"], d["r_pixel"], d["r_horizontal"], d["r_altitude"],
            d["bonus_visible"], d["bonus_success"],
            d["stage"], d["stage_name"], d["termination_reason"]
        ])


init_csv()


# ============================================================
# SUPERVISOR + DEVICES
# ============================================================
robot = Supervisor()
TIME_STEP = int(robot.getBasicTimeStep())

cam = robot.getDevice("camera")
cam.enable(TIME_STEP)

self_node   = robot.getSelf()
trans_field = self_node.getField("translation")
rot_field   = self_node.getField("rotation")

aruco_box = robot.getFromDef("ARUCO_BOX")
if aruco_box is None:
    print("[ERROR] ARUCO_BOX DEF not found!")
    raise SystemExit

size_field = aruco_box.getField("size")
MIN_SCALE = 0.05
MAX_SCALE = 1.0

# Camera intrinsics (1080p from world; read dynamically)
w = cam.getWidth()
h = cam.getHeight()
try:
    hfov = cam.getFov()
except:
    hfov = 1.0472  # ~60°

fx = 0.5 * w / np.tan(hfov / 2)
fy = fx
cx, cy = w / 2, h / 2

K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]], dtype=np.float32)
dist = np.zeros(5, dtype=np.float32)


# ============================================================
# ARUCO
# ============================================================
ARUCO_SIZE_M = 0.8
ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS       = cv2.aruco.DetectorParameters()
detector     = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)


# ============================================================
# CURRICULUM (with hysteresis)
# ============================================================
CURRIC = [
    {"name": "Stage 1: Very Easy", "min_h": 2,  "max_h": 6,  "lateral": 1, "target_sr": 0.70},
    {"name": "Stage 2: Easy",      "min_h": 5,  "max_h": 10, "lateral": 2, "target_sr": 0.68},
    {"name": "Stage 3: Medium",    "min_h": 8,  "max_h": 15, "lateral": 3, "target_sr": 0.65},
    {"name": "Stage 4: Hard",      "min_h": 10, "max_h": 22, "lateral": 5, "target_sr": 0.62},
    {"name": "Stage 5: Expert",    "min_h": 12, "max_h": 30, "lateral": 7, "target_sr": 0.60},
]

current_stage = 0
episode       = 0
step_count    = 0
success_hist  = []
state_version = 0  # for synchronized stepping


def get_stage():
    """Read stage from file if present, else keep local."""
    global current_stage
    d = json_read(CURRIC_JSON)
    if d and "stage" in d:
        current_stage = int(d["stage"])
    return CURRIC[current_stage]


# ============================================================
# RESET POSITION
# ============================================================
def reset_position():
    """Reset drone to random pos in current stage, ensuring marker is visible."""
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

        # let camera update
        for _ in range(10):
            robot.step(TIME_STEP)

        img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None and 0 in ids.flatten():
            print(f"[RESET] Stage {current_stage} OK after {attempt+1} tries.")
            return

        print(f"[RESET] Attempt {attempt+1}: marker NOT visible")

    # fallback: directly above marker
    st = get_stage()
    z_fallback = max(3.0, st["min_h"])
    trans_field.setSFVec3f([0.0, 0.0, z_fallback])
    rot_field.setSFRotation([0, 0, 1, 0])
    robot.step(TIME_STEP)
    print("[RESET] WARNING: Fallback position used.")


reset_position()


# ============================================================
# MAIN LOOP
# ============================================================
while robot.step(TIME_STEP) != -1:
    step_count += 1
    state_version += 1

    # ----- Camera frame -----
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

            # Reject tiny / noisy detections
            if marker_area < 5 or pixel_error > 2.0:
                marker_visible = False

            if marker_visible:
                try:
                    img_pts = pts.astype(np.float32)
                    s = ARUCO_SIZE_M
                    obj_pts = np.array([
                        [-s/2,  s/2, 0],
                        [ s/2,  s/2, 0],
                        [ s/2, -s/2, 0],
                        [-s/2, -s/2, 0],
                    ], dtype=np.float32)
                    ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist)
                    if ok:
                        tvec = tvec_sol.flatten()
                except Exception:
                    tvec = np.zeros(3)

    # ----- Pose -----
    pos = np.array(trans_field.getSFVec3f())
    x, y, z = pos  # altitude is z

    # Marker scale vs altitude (correct ordering)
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

    # ========================================================
    # REWARD (Option A – small gradients)
    # ========================================================
    r_pixel      = -1.0 * pixel_error                # alignment
    r_horizontal = -0.05 * horizontal_dist           # lateral pen
    r_altitude   = -0.02 * abs(z - 0.2)              # prefer near 0.2 m
    bonus_visible = 0.5 if marker_visible else 0.0   # mild bonus
    bonus_success = 0.0

    if marker_visible and pixel_error < 0.05 and z < 0.2:
        bonus_success = 10.0                          # smaller success bonus

    reward = r_pixel + r_horizontal + r_altitude + bonus_visible + bonus_success

    # ========================================================
    # TERMINATION
    # ========================================================
    done = False
    success = False
    term = "ongoing"

    if marker_visible and pixel_error < 0.05 and z < 0.15:
        done = True
        success = True
        term = "success"
        success_hist.append(1)

    elif z < 0.05:
        done = True
        term = "ground"
        success_hist.append(0)

    elif step_count > 600:
        done = True
        term = "timeout"
        success_hist.append(0)

    # ========================================================
    # CSV logging
    # ========================================================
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
        "r_altitude": r_altitude,
        "bonus_visible": bonus_visible,
        "bonus_success": bonus_success,
        "stage": current_stage,
        "stage_name": st["name"],
        "termination_reason": term
    })

    # ========================================================
    # Send state JSON (with reward_components + state_version)
    # ========================================================
    json_write(STATE_JSON, {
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
            "altitude": float(r_altitude),
            "bonus_visible": float(bonus_visible),
            "bonus_success": float(bonus_success),
        }
    })

    # ========================================================
    # Read action from Python
    # ========================================================
    a = json_read(ACTION_JSON)
    action_vec = np.zeros(3, dtype=float)

    if isinstance(a, dict) and "action" in a:
        try:
            action_vec = np.array(a["action"], dtype=float)
        except Exception:
            action_vec = np.zeros(3, dtype=float)

    # Clear action file
    try:
        with open(ACTION_JSON, "w") as f:
            f.write("")
    except Exception:
        pass

    # ========================================================
    # APPLY ACTION – altitude-aware movement (Option A)
    # ========================================================
    if not done:
        # normalize & clip
        action_vec = np.clip(action_vec, -1.0, 1.0)

        # smaller moves at high altitude
        # scale in [0.006, 0.03] roughly for z in [30, 0]
        movement_scale = 0.03 * (0.3 + 0.7 * np.exp(-0.1 * z))

        new_pos = pos + action_vec * movement_scale
        new_pos[2] = max(0.05, new_pos[2])  # min altitude

        # bounds
        if (abs(new_pos[0]) > 30.0 or
            abs(new_pos[1]) > 30.0 or
            new_pos[2] > 35.0):
            done = True
            term = "bounds"
            success_hist.append(0)
        else:
            trans_field.setSFVec3f(new_pos.tolist())

    # ========================================================
    # EPISODE END + CURRICULUM HYSTERESIS
    # ========================================================
    if done:
        print(f"[EP {episode}] {term} | steps={step_count} | success={success}")
        episode += 1

        # rolling success over last 60 episodes
        recent = success_hist[-60:] if len(success_hist) >= 10 else success_hist
        recent_sr = float(np.mean(recent)) if recent else 0.0

        up_target   = CURRIC[current_stage]["target_sr"]
        down_target = up_target * 0.5

        if recent_sr >= up_target and current_stage < len(CURRIC) - 1:
            current_stage += 1
            print(f"[CURRICULUM] ↑ Stage {current_stage} ({CURRIC[current_stage]['name']})")
        elif recent_sr <= down_target and current_stage > 0:
            current_stage -= 1
            print(f"[CURRICULUM] ↓ Stage {current_stage} ({CURRIC[current_stage]['name']})")

        # persist curriculum
        json_write(CURRIC_JSON, {"stage": current_stage})

        robot.step(TIME_STEP * 5)
        reset_position()