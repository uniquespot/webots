"""
simple_controller.py
- synchronized stepping
- writes state_version++
- TB-friendly clean JSON output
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
# Paths
# ============================================================
BASE = Path("C:/temp") if os.name == "nt" else Path("/tmp")
BASE.mkdir(exist_ok=True)

STATE_JSON  = BASE / "webots_state.json"
ACTION_JSON = BASE / "webots_action.json"
CURRIC_JSON = BASE / "webots_curriculum.json"
STEP_CSV    = BASE / "controller_steps.csv"


# ============================================================
# JSON safe I/O
# ============================================================
def json_write(path: Path, data):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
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
    if not path.exists():
        return None
    for _ in range(6):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            time.sleep(0.005)
        except:
            return None
    return None


# ============================================================
# Controller setup
# ============================================================
robot = Supervisor()
TIME_STEP = int(robot.getBasicTimeStep())

cam = robot.getDevice("camera")
cam.enable(TIME_STEP)

self_node   = robot.getSelf()
trans_field = self_node.getField("translation")
rot_field   = self_node.getField("rotation")

aruco_box = robot.getFromDef("ARUCO_BOX")
size_field = aruco_box.getField("size")

MIN_SCALE = 0.05
MAX_SCALE = 1.0

# Camera intrinsics
w = cam.getWidth()
h = cam.getHeight()
hfov = cam.getFov()
fx = 0.5 * w / np.tan(hfov / 2)
fy = fx
cx, cy = w/2, h/2

K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], np.float32)
dist = np.zeros(5, np.float32)


# ============================================================
# ArUco
# ============================================================
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)


# ============================================================
# Curriculum
# ============================================================
CURRIC = [
    {"name":"Stage 1", "min_h":2, "max_h":6, "lateral":1, "target_sr":0.7},
    {"name":"Stage 2", "min_h":5, "max_h":10, "lateral":2, "target_sr":0.68},
    {"name":"Stage 3", "min_h":8, "max_h":15, "lateral":3, "target_sr":0.65},
    {"name":"Stage 4", "min_h":10,"max_h":22,"lateral":5,"target_sr":0.62},
    {"name":"Stage 5", "min_h":12,"max_h":30,"lateral":7,"target_sr":0.60},
]

current_stage = 0
episode = 0
step_count = 0
success_hist = []
state_version = 0


def get_stage():
    global current_stage
    d = json_read(CURRIC_JSON)
    if d and "stage" in d:
        current_stage = int(d["stage"])
    return CURRIC[current_stage]


# ============================================================
# Reset
# ============================================================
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

        trans_field.setSFVec3f([x,y,z])
        rot_field.setSFRotation([0,0,1,yaw])

        step_count = 0

        for _ in range(10):
            robot.step(TIME_STEP)

        img = np.frombuffer(cam.getImage(), np.uint8).reshape((h,w,4))[:,:, :3]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None and 0 in ids.flatten():
            print(f"[RESET] OK after {attempt+1}")
            return

        print(f"[RESET] Attempt {attempt+1}: not visible")

    # fallback
    trans_field.setSFVec3f([0,0,max(3.0, st["min_h"])])
    rot_field.setSFRotation([0,0,1,0])
    robot.step(TIME_STEP)


reset_position()


# ============================================================
# Main loop
# ============================================================
while robot.step(TIME_STEP) != -1:

    step_count += 1
    state_version += 1

    # camera
    img = np.frombuffer(cam.getImage(), np.uint8).reshape((h,w,4))[:,:,:3]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)

    marker_visible=False
    dx=dy=pixel_error=0
    marker_area=0
    tvec=np.zeros(3)

    # detection
    if ids is not None:
        ids_f = ids.flatten()
        if 0 in ids_f:
            idx = int(np.where(ids_f==0)[0][0])
            pts = corners[idx][0]
            marker_visible=True

            c = pts.mean(axis=0)
            dx = (c[0]-cx)/cx
            dy = (c[1]-cy)/cy
            pixel_error = float(np.sqrt(dx*dx+dy*dy))
            marker_area = float(cv2.contourArea(pts))

            if marker_area<5 or pixel_error>2.0:
                marker_visible=False

            # pose
            if marker_visible:
                obj_pts=np.array([
                    [-0.4, 0.4,0],
                    [ 0.4, 0.4,0],
                    [ 0.4,-0.4,0],
                    [-0.4,-0.4,0]
                ],np.float32)
                try:
                    ok,rvec,tvec_sol=cv2.solvePnP(obj_pts,pts.astype(np.float32),K,dist)
                    if ok: tvec=tvec_sol.flatten()
                except:
                    pass

    # robot pose
    pos = np.array(trans_field.getSFVec3f())
    x,y,z = pos

    # scale
    if z<5: scale=0.3
    elif z<10: scale=0.5
    else: scale=1.0
    scale=max(MIN_SCALE,min(MAX_SCALE,scale))
    size_field.setSFVec3f([scale,scale,0.01])

    yaw = rot_field.getSFRotation()[3]
    horiz = float(np.sqrt(x*x+y*y))
    st = get_stage()

    reward = -pixel_error*5 - horiz*0.3 - abs(z-0.2)*0.1
    if marker_visible: reward+=1
    if marker_visible and pixel_error<0.05 and z<0.15:
        reward+=100

    # termination
    done=False
    success=False
    reason="ongoing"

    if marker_visible and pixel_error<0.05 and z<0.15:
        done=True; success=True; reason="success"
        success_hist.append(1)

    elif z<0.05:
        done=True; reason="ground"; success_hist.append(0)

    elif step_count>600:
        done=True; reason="timeout"; success_hist.append(0)

    # write state
    json_write(STATE_JSON,{
        "state_version": state_version,
        "obs":[float(dx),float(dy),float(z),float(marker_visible)],
        "reward":float(reward),
        "done":bool(done),
        "success":bool(success),
        "episode":int(episode),
        "step":int(step_count),
        "stage":int(current_stage),
        "stage_name":st["name"],
        "termination_reason":reason
    })

    # read action
    a = json_read(ACTION_JSON)
    action=np.zeros(3)
    if a and "action" in a:
        try:
            action = np.array(a["action"],float)
        except:
            pass

    # clear action
    try:
        with open(ACTION_JSON,"w") as f: f.write("")
    except:
        pass

    if not done:
        action=np.clip(action,-0.6,0.6)
        new_pos=pos + action*0.03
        new_pos[2]=max(0.05,new_pos[2])

        if abs(new_pos[0])>30 or abs(new_pos[1])>30 or new_pos[2]>35:
            done=True; reason="bounds"; success_hist.append(0)
        else:
            trans_field.setSFVec3f(list(new_pos))

    if done:
        print(f"[EP {episode}] {reason}")
        episode+=1
        recent=np.mean(success_hist[-50:]) if len(success_hist)>30 else 0
        if current_stage<len(CURRIC)-1 and recent>=st["target_sr"]:
            current_stage+=1
            json_write(CURRIC_JSON,{"stage":current_stage})
        robot.step(TIME_STEP*5)
        reset_position()


###############################################################
# Working Perfectly with irregular steps
###############################################################
# """
# simple_controller.py

# Webots Supervisor controller for vision-based landing with:
# - ArUco ID 0 detection (DICT_4X4_50)
# - Observation: [dx, dy, altitude_z, visible]
# - JSON IPC with Python RL (webots_state.json / webots_action.json)
# - Marker size scaling vs height
# - Curriculum up to 30m, lateral ±7m
# - Smooth, bounded movement control
# - CSV logging of all steps
# """

# from controller import Supervisor
# import numpy as np
# import cv2
# import json
# import os
# import time
# import csv
# import shutil
# from pathlib import Path

# # ================================================================
# # PATHS (Windows-safe)
# # ================================================================
# if os.name == "nt":
#     BASE = Path("C:/temp")
# else:
#     BASE = Path("/tmp")

# BASE.mkdir(exist_ok=True)

# STATE_JSON   = BASE / "webots_state.json"
# ACTION_JSON  = BASE / "webots_action.json"
# CURRIC_JSON  = BASE / "webots_curriculum.json"
# STEP_CSV     = BASE / "controller_steps.csv"


# # ================================================================
# # JSON I/O HELPERS (WINDOWS-SAFE)
# # ================================================================
# def json_read(path: Path):
#     """Read JSON safely, tolerant to partial writes."""
#     if not path.exists():
#         return None
#     for _ in range(6):
#         try:
#             with open(path, "r", encoding="utf-8") as f:
#                 return json.load(f)
#         except json.JSONDecodeError:
#             time.sleep(0.01)
#         except Exception:
#             return None
#     return None


# def json_write_safe(path: Path, data):
#     """Write JSON using temp file + copy (no os.replace, Windows-safe)."""
#     tmp = path.with_suffix(".tmp")
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     # Try remove old file
#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     # Copy tmp → final (retry a bit if locked)
#     for _ in range(10):
#         try:
#             shutil.copyfile(tmp, path)
#             return
#         except PermissionError:
#             time.sleep(0.01)


# # ================================================================
# # CSV LOGGING
# # ================================================================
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
#             "horizontal_dist", "reward",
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
#             d["horizontal_dist"], d["reward"],
#             d["stage"], d["stage_name"], d["termination_reason"]
#         ])


# init_csv()


# # ================================================================
# # SUPERVISOR + DEVICES
# # ================================================================
# robot = Supervisor()
# TIME_STEP = int(robot.getBasicTimeStep())

# cam = robot.getDevice("camera")
# cam.enable(TIME_STEP)

# self_node   = robot.getSelf()
# trans_field = self_node.getField("translation")
# rot_field   = self_node.getField("rotation")

# # ArUco box for dynamic scaling
# aruco_box = robot.getFromDef("ARUCO_BOX")
# if aruco_box is None:
#     print("[ERROR] ARUCO_BOX DEF not found!")
#     raise SystemExit

# size_field = aruco_box.getField("size")
# MIN_SCALE = 0.05
# MAX_SCALE = 1.0

# # Camera intrinsics
# w = cam.getWidth()
# h = cam.getHeight()
# try:
#     hfov = cam.getFov()
# except:
#     hfov = 1.0472  # fallback

# fx = 0.5 * w / np.tan(hfov / 2)
# fy = fx
# cx, cy = w / 2, h / 2

# K = np.array([[fx, 0,   cx],
#               [0,  fy,  cy],
#               [0,  0,   1 ]], dtype=np.float32)
# dist = np.zeros(5, dtype=np.float32)


# # ================================================================
# # ARUCO SETUP (ID 0 ONLY)
# # ================================================================
# ARUCO_SIZE_M = 0.8
# ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# PARAMS = cv2.aruco.DetectorParameters()

# PARAMS.minMarkerPerimeterRate = 0.02
# PARAMS.maxMarkerPerimeterRate = 4.0
# PARAMS.polygonalApproxAccuracyRate = 0.03
# PARAMS.adaptiveThreshConstant = 7
# PARAMS.adaptiveThreshWinSizeMin = 5
# PARAMS.adaptiveThreshWinSizeMax = 35
# PARAMS.adaptiveThreshWinSizeStep = 10
# PARAMS.minCornerDistanceRate = 0.04
# PARAMS.minDistanceToBorder = 4
# PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
# PARAMS.cornerRefinementWinSize = 5
# PARAMS.minMarkerDistanceRate = 0.025

# detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)


# # ================================================================
# # CURRICULUM
# # ================================================================
# CURRIC = [
#     {"name": "Stage 1: Very Easy", "min_h": 2,  "max_h": 6,  "lateral": 1, "target_sr": 0.70},
#     {"name": "Stage 2: Easy",      "min_h": 5,  "max_h": 10, "lateral": 2, "target_sr": 0.68},
#     {"name": "Stage 3: Medium",    "min_h": 8,  "max_h": 15, "lateral": 3, "target_sr": 0.65},
#     {"name": "Stage 4: Hard",      "min_h": 10, "max_h": 22, "lateral": 5, "target_sr": 0.62},
#     {"name": "Stage 5: Expert",    "min_h": 12, "max_h": 30, "lateral": 7, "target_sr": 0.60},
# ]

# current_stage   = 0
# episode         = 0
# step_count      = 0
# success_history = []


# def get_stage():
#     global current_stage
#     d = json_read(CURRIC_JSON)
#     if d and "stage" in d:
#         current_stage = int(d["stage"])
#     return CURRIC[current_stage]


# # ================================================================
# # RESET POSITION (ENSURE MARKER VISIBLE)
# # ================================================================
# def reset_position():
#     global step_count

#     MAX_TRIES = 20

#     for attempt in range(MAX_TRIES):
#         stage = get_stage()
#         lateral = stage["lateral"]

#         # x, y lateral; z altitude
#         x = np.random.uniform(-lateral, lateral)
#         y = np.random.uniform(-lateral, lateral)
#         z = np.random.uniform(stage["min_h"], stage["max_h"])

#         yaw = np.random.uniform(-np.pi, np.pi)

#         trans_field.setSFVec3f([x, y, z])
#         rot_field.setSFRotation([0, 0, 1, yaw])

#         step_count = 0

#         # Warmup frames for camera
#         for _ in range(15):
#             robot.step(TIME_STEP)

#         img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#         gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#         corners, ids, _ = detector.detectMarkers(gray)

#         if ids is not None:
#             ids = ids.flatten()
#             if 0 in ids:
#                 print(f"[RESET] Stage {current_stage}, OK after {attempt + 1} tries.")
#                 return

#         print(f"[RESET] Attempt {attempt + 1}: marker NOT visible")

#     # Fallback
#     print("[RESET] WARNING: using fallback position above marker.")
#     stage = get_stage()
#     z_fallback = max(3.0, stage["min_h"])
#     trans_field.setSFVec3f([0.0, 0.0, z_fallback])
#     rot_field.setSFRotation([0, 0, 1, 0])
#     robot.step(TIME_STEP)


# # Initial reset
# reset_position()


# # ================================================================
# # MAIN LOOP
# # ================================================================
# while robot.step(TIME_STEP) != -1:
#     # print("[DEBUG] simple_controller running step", robot.getTime())

#     step_count += 1

#     # ----- Camera frame -----
#     img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#     corners, ids, _ = detector.detectMarkers(gray)

#     marker_visible = False
#     dx = dy = pixel_error = 0.0
#     marker_area = 0.0
#     tvec = np.zeros(3)

#     # ----- ArUco ID 0 detection -----
#     if ids is not None:
#         ids_flat = ids.flatten()
#         if 0 in ids_flat:
#             idx = int(np.where(ids_flat == 0)[0][0])
#             pts = corners[idx][0]
#             marker_visible = True

#             center = pts.mean(axis=0)
#             dx = (center[0] - cx) / cx
#             dy = (center[1] - cy) / cy
#             pixel_error = float(np.sqrt(dx*dx + dy*dy))
#             marker_area = float(cv2.contourArea(pts))

#             if marker_area < 5 or pixel_error > 2.0:
#                 marker_visible = False

#             # Pose estimation (optional)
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

#                     if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE"):
#                         flag = cv2.SOLVEPNP_IPPE_SQUARE
#                     else:
#                         flag = cv2.SOLVEPNP_ITERATIVE

#                     ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
#                     if ok:
#                         tvec = tvec_sol.flatten().astype(float)
#                 except:
#                     tvec = np.zeros(3)

#     # ----- Pose -----
#     pos = np.array(trans_field.getSFVec3f())
#     x, y, z = pos  # altitude is z

#     # Marker scale vs altitude
#     if z <= 5:
#         scale = 0.3
#     elif z <= 2:
#         scale = 0.1
#     else:
#         scale = 1.0
#     scale = min(MAX_SCALE, max(MIN_SCALE, scale))
#     size_field.setSFVec3f([scale, scale, 0.01])

#     yaw = rot_field.getSFRotation()[3]
#     yaw_deg = float(np.degrees(yaw))
#     horizontal_dist = float(np.sqrt(x * x + y * y))

#     stage = get_stage()

#     # ----- Reward -----
#     reward = -pixel_error * 5.0 - horizontal_dist * 0.3 - abs(z - 0.2) * 0.1
#     if marker_visible:
#         reward += 1.0
#     if marker_visible and pixel_error < 0.05 and z < 0.2:
#         reward += 100.0

#     # ----- Termination -----
#     done = False
#     success = False
#     term = "ongoing"

#     if marker_visible and pixel_error < 0.05 and z < 0.15:
#         done = True
#         success = True
#         term = "success"
#         success_history.append(1)

#     elif z < 0.05:
#         done = True
#         term = "ground"
#         success_history.append(0)

#     elif step_count > 600:
#         done = True
#         term = "timeout"
#         success_history.append(0)

#     # ----- CSV logging -----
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
#         "stage": current_stage,
#         "stage_name": stage["name"],
#         "termination_reason": term
#     })

#     # ----- Send state JSON to Python -----
#     json_write_safe(STATE_JSON, {
#         "obs": [float(dx), float(dy), float(z), float(marker_visible)],
#         "reward": float(reward),
#         "done": bool(done),
#         "success": bool(success),
#         "episode": int(episode),
#         "step": int(step_count),
#         "stage": int(current_stage),
#         "stage_name": stage["name"],
#         "termination_reason": term
#     })

#     # ----- Read action from Python -----
#     a = json_read(ACTION_JSON)
#     action_vec = np.zeros(3, dtype=float)

#     if isinstance(a, dict) and "action" in a:
#         try:
#             action_vec = np.array(a["action"], dtype=float)
#         except Exception as e:
#             print("[ERROR] Invalid action format:", e, a)
#             action_vec = np.zeros(3, dtype=float)

#     # Clear action file
#     try:
#         with open(ACTION_JSON, "w") as f:
#             f.write("")
#     except:
#         pass

#     # ----- Improved movement control -----
#     if not done:
#         # Clip actions
#         action_vec = np.clip(action_vec, -0.6, 0.6)

#         movement_scale = 0.03  # 3 cm/step
#         new_pos = pos + action_vec * movement_scale

#         # Altitude lower bound
#         new_pos[2] = max(0.05, new_pos[2])

#         # Range safety bound
#         MAX_RANGE = 30.0
#         if (abs(new_pos[0]) > MAX_RANGE or
#             abs(new_pos[1]) > MAX_RANGE or
#             new_pos[2] > 35.0):
#             done = True
#             term = "out_of_bounds"
#             success = False
#             success_history.append(0)
#             print("[SAFETY] Out of bounds → terminating episode.")
#         else:
#             trans_field.setSFVec3f(new_pos.tolist())
#             print("[DEBUG] Moved to:", new_pos)

#     # If episode ended, handle curriculum + reset
#     if done:
#         print(f"[EPISODE] #{episode} ended: {term} | steps={step_count} | success={success}")
#         episode += 1

#         recent_sr = np.mean(success_history[-60:]) if len(success_history) >= 40 else 0.0
#         if current_stage < len(CURRIC) - 1 and recent_sr >= stage["target_sr"]:
#             current_stage += 1
#             json_write_safe(CURRIC_JSON, {"stage": current_stage})
#             print(f"[CURRICULUM] → Stage {current_stage} ({CURRIC[current_stage]['name']})")

#         robot.step(TIME_STEP * 10)
#         reset_position()














#######################################################``
# Working perfectly but big drifts
##########  #############################################
# """
# Final Webots controller with:
# - SIYI A8 Mini 4K camera (4096×2160, ~70° FOV)
# - Curriculum up to 30 meters
# - Lateral offsets up to ±7 m
# - Pure JSON IPC
# - Downward camera (1 0 0 -1.5708)
# - Hard filter: detect ONLY ArUco ID-0
# - High-altitude tuned detection (no false positives)
# - solvePnP-based pose estimation fallback
# - Reset until visible logic
# - CSV logging
# """

# from controller import Supervisor
# import numpy as np
# import cv2
# import json
# import os
# import time
# import uuid
# from pathlib import Path
# import csv

# # ================================================================
# # FILE PATHS (Windows or Linux)
# # ================================================================
# if os.name != 'nt':
#     BASE = Path("/tmp")
# else:
#     BASE = Path("C:/temp")

# BASE.mkdir(exist_ok=True)

# STATE_JSON  = BASE / "webots_state.json"
# ACTION_JSON = BASE / "webots_action.json"
# CURRIC_JSON = BASE / "webots_curriculum.json"
# STEP_CSV    = BASE / "controller_steps.csv"


# # ================================================================
# # JSON ATOMIC I/O
# # ================================================================
# import shutil

# def json_write(path: Path, data):
#     tmp = path.with_suffix(".tmp")

#     # 1. Write full JSON to TMP file
#     with open(tmp, "w", encoding="utf-8") as f:
#         json.dump(data, f)

#     # 2. Try removing old file (ignore errors)
#     try:
#         if path.exists():
#             os.remove(path)
#     except:
#         pass

#     # 3. Copy tmp → final (Windows-safe)
#     #    NO replace(), NO rename()
#     try:
#         shutil.copyfile(tmp, path)
#     except PermissionError:
#         # If still locked, retry with small waits
#         for _ in range(5):
#             time.sleep(0.01)
#             try:
#                 shutil.copyfile(tmp, path)
#                 break
#             except:
#                 continue
# def json_read(path: Path):
#     if not path.exists():
#         return None
#     for _ in range(4):
#         try:
#             with open(path, "r") as f:
#                 return json.load(f)
#         except:
#             time.sleep(0.01)
#     return None




# # ================================================================
# # CSV LOGGER
# # ================================================================
# def init_csv():
#     with open(STEP_CSV, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow([
#             "time","episode","step",
#             "x","y","z","yaw_deg",
#             "dx","dy","pixel_error",
#             "marker_visible","marker_area",
#             "tvec_x","tvec_y","tvec_z",
#             "horizontal_dist","reward",
#             "stage","stage_name","termination_reason"
#         ])

# def append_csv(robot, ep, step, d):
#     with open(STEP_CSV, "a", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow([
#             robot.getTime(), ep, step,
#             d["x"], d["y"], d["z"],
#             d["yaw_deg"],
#             d["dx"], d["dy"], d["pixel_error"],
#             d["marker_visible"],
#             d["marker_area"],
#             d["tvec_x"], d["tvec_y"], d["tvec_z"],
#             d["horizontal_dist"],
#             d["reward"],
#             d["stage"], d["stage_name"],
#             d["termination_reason"]
#         ])

# init_csv()



# # ================================================================
# # SUPERVISOR SETUP
# # ================================================================
# robot = Supervisor()
# TIME_STEP = int(robot.getBasicTimeStep())

# cam = robot.getDevice("camera")
# cam.enable(TIME_STEP)

# self_node = robot.getSelf()
# trans_field = self_node.getField("translation")
# rot_field   = self_node.getField("rotation")

# aruco_box = robot.getFromDef("ARUCO_BOX")
# if aruco_box is None:
#     print("[ERROR] ARUCO_BOX not found!")
#     exit()

# size_field = aruco_box.getField("size")
# MIN_SCALE = 0.05
# MAX_SCALE = 1.0

# # ================================================================
# # SIYI A8 MINI 4K CAMERA MODEL
# # ================================================================
# w, h = 4096, 2160
# hfov = 1.22173  # ~70 degrees

# fx = 0.5 * w / np.tan(hfov/2)
# fy = fx
# cx, cy = w/2, h/2

# K = np.array([
#     [fx, 0,  cx],
#     [0,  fy, cy],
#     [0,  0,   1]
# ], dtype=np.float32)

# dist = np.zeros(5, dtype=np.float32)



# # ================================================================
# # ARUCO SETUP (ID-0 ONLY)
# # ================================================================
# ARUCO_SIZE_M = 0.8
# ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# PARAMS = cv2.aruco.DetectorParameters()

# # High-altitude safe tuning (NO FALSE POSITIVES)
# PARAMS.minMarkerPerimeterRate = 0.02
# PARAMS.maxMarkerPerimeterRate = 4.0

# PARAMS.polygonalApproxAccuracyRate = 0.03
# PARAMS.adaptiveThreshConstant = 7
# PARAMS.adaptiveThreshWinSizeMin = 5
# PARAMS.adaptiveThreshWinSizeMax = 35
# PARAMS.adaptiveThreshWinSizeStep = 10

# PARAMS.minCornerDistanceRate = 0.04
# PARAMS.minDistanceToBorder = 4

# PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
# PARAMS.cornerRefinementWinSize = 5

# PARAMS.minMarkerDistanceRate = 0.025

# detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)



# # ================================================================
# # CURRICULUM
# # ================================================================
# CURRIC = [
#     {"name":"Stage 1: Very Easy", "min_h":2, "max_h":6, "lateral":1, "target_sr":0.70},
#     {"name":"Stage 2: Easy",      "min_h":5, "max_h":10,"lateral":2, "target_sr":0.68},
#     {"name":"Stage 3: Medium",    "min_h":8, "max_h":15,"lateral":3, "target_sr":0.65},
#     {"name":"Stage 4: Hard",      "min_h":10,"max_h":22,"lateral":5, "target_sr":0.62},
#     {"name":"Stage 5: Expert",    "min_h":12,"max_h":30,"lateral":7, "target_sr":0.60},
# ]

# current_stage = 0
# episode = 0
# step_count = 0
# success_history = []


# def get_stage():
#     global current_stage
#     d = json_read(CURRIC_JSON)
#     if d and "stage" in d:
#         current_stage = d["stage"]
#     return CURRIC[current_stage]



# # ================================================================
# # RESET POSITION — ensures marker visible
# # ================================================================
# def reset_position():
#     global step_count

#     MAX_TRIES = 20

#     for attempt in range(MAX_TRIES):

#         stage = get_stage()

#         # Randomized based on curriculum
#         lateral = stage["lateral"]
#         x = np.random.uniform(-lateral, lateral)
#         y = np.random.uniform(-lateral, lateral)
#         z = np.random.uniform(stage["min_h"], stage["max_h"])

#         yaw = np.random.uniform(-np.pi, np.pi)

#         # Apply transform
#         trans_field.setSFVec3f([x, y, z])
#         rot_field.setSFRotation([0, 0, 1, yaw])

#         step_count = 0

#         # Warm-up frames (critical for 4K)
#         for _ in range(15):
#             robot.step(TIME_STEP)

#         # Capture frame
#         img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#         gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#         corners, ids, _ = detector.detectMarkers(gray)

#         if ids is not None:
#             ids = ids.flatten()
#             if 0 in ids:
#                 print(f"[RESET] Stage {current_stage}, OK after {attempt+1} tries.")
#                 return

#         print(f"[RESET] Attempt {attempt+1}: marker NOT visible")

#     # Fallback directly above marker
#     print("[RESET] WARNING: Fallback position used.")
#     trans_field.setSFVec3f([0, 0, max(3, stage["min_h"])])
#     rot_field.setSFRotation([0,0,1,0])
#     robot.step(TIME_STEP)



# # ================================================================
# # INITIAL RESET
# # ================================================================
# reset_position()



# # ================================================================
# # MAIN LOOP
# # ================================================================
# while robot.step(TIME_STEP) != -1:
#     print("[DEBUG] simple_controller running step", robot.getTime())

#     step_count += 1

#     # --- Camera frame ---
#     img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3]
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

#     corners, ids, _ = detector.detectMarkers(gray)

#     marker_visible = False
#     dx = dy = pixel_error = 0.0
#     marker_area = 0.0
#     tvec = np.zeros(3)

#     # ====================================================
#     # ARUCO ID-0 ONLY DETECTION
#     # ====================================================
#     id0 = -1
#     if ids is not None:
#         ids = ids.flatten()
#         if 0 in ids:
#             id0 = int(np.where(ids == 0)[0][0])
#             pts = corners[id0][0]
#             marker_visible = True

#             center = pts.mean(axis=0)
#             dx = (center[0] - cx) / cx
#             dy = (center[1] - cy) / cy
#             pixel_error = float(np.sqrt(dx*dx + dy*dy))

#             marker_area = float(cv2.contourArea(pts))

#             # Reject impossibly tiny/noisy detections
#             if marker_area < 5 or pixel_error > 2.0:
#                 marker_visible = False

#             # Pose estimation (solvePnP fallback)
#             try:
#                 img_pts = pts.astype(np.float32)
#                 s = ARUCO_SIZE_M
#                 obj_pts = np.array([
#                     [-s/2,  s/2, 0],
#                     [ s/2,  s/2, 0],
#                     [ s/2, -s/2, 0],
#                     [-s/2, -s/2, 0],
#                 ], dtype=np.float32)

#                 flag = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2,"SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE

#                 ok, rvec, tvec_sol = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flag)
#                 if ok:
#                     tvec = tvec_sol.flatten().astype(float)

#             except:
#                 tvec = np.zeros(3)



#     # ====================================================
#     # ROBOT POSE
#     # ====================================================
#     pos = np.array(trans_field.getSFVec3f())
#     x, y, z = pos
#     z_height = float(z)  # drone altitude from simple_controller

#     if z_height <= 3.0:
#         scale = 0.02
#     elif z_height <= 5.0:
#         scale = 0.05
#     else:
#         scale = 1.0

#     scale = min(MAX_SCALE, max(MIN_SCALE, scale))
#     size_field.setSFVec3f([scale, scale, 0.01])
#     yaw = rot_field.getSFRotation()[3]
#     yaw_deg = float(np.degrees(yaw))
#     horizontal_dist = float(np.sqrt(x*x + z*z))

#     stage = get_stage()



#     # ====================================================
#     # REWARD LOGIC
#     # ====================================================
#     reward = -pixel_error*5 - horizontal_dist*0.3 - abs(z-0.2)*0.1
#     if marker_visible:
#         reward += 1
#     if marker_visible and pixel_error < 0.05 and z < 0.2:
#         reward += 100



#     # ====================================================
#     # TERMINATION
#     # ====================================================
#     done = False
#     success = False
#     term = "ongoing"

#     if marker_visible and pixel_error < 0.05 and z < 0.15:
#         done = True
#         success = True
#         term = "success"
#         success_history.append(1)

#     elif z < 0.05:
#         done = True
#         term = "ground"
#         success_history.append(0)

#     elif step_count > 600:
#         done = True
#         term = "timeout"
#         success_history.append(0)



#     # ====================================================
#     # CSV LOG ENTRY
#     # ====================================================
#     append_csv(robot, episode, step_count, {
#         "x":x, "y":y, "z":z,
#         "yaw_deg":yaw_deg,
#         "dx":dx,"dy":dy,
#         "pixel_error":pixel_error,
#         "marker_visible":int(marker_visible),
#         "marker_area":marker_area,
#         "tvec_x":float(tvec[0]),
#         "tvec_y":float(tvec[1]),
#         "tvec_z":float(tvec[2]),
#         "horizontal_dist":horizontal_dist,
#         "reward":reward,
#         "stage":current_stage,
#         "stage_name":stage["name"],
#         "termination_reason":term
#     })



#     # ====================================================
#     # SEND STATE TO PYTHON
#     # ====================================================
#     print("[DEBUG] Ready to write JSON state...")
#     json_write(STATE_JSON, {
#         "obs":[dx, dy, z, float(marker_visible)],
#         "reward":reward,
#         "done":done,
#         "success":success,
#         "episode":episode,
#         "step":step_count,
#         "stage":current_stage,
#         "stage_name":stage["name"],
#         "termination_reason":term
#     })



#     # ====================================================
#     # READ ACTION FROM PYTHON
#     # ====================================================
#     # --------------------------
#     # ACTION FROM Python (JSON)
#     # --------------------------
#     a = json_read(ACTION_JSON)

#     # Default: no movement
#     action_vec = np.zeros(3, dtype=float)

#     if a is not None:
#         # Expecting {"action": [dx, dy, dz]}
#         if isinstance(a, dict) and "action" in a:
#             try:
#                 action_vec = np.array(a["action"], dtype=float)
#             except:
#                 print  ("[ERROR] Invalid action format!", a["action"])
#                 action_vec = np.zeros(3, dtype=float)

#     # Clear action file after reading
#     try:
#         with open(ACTION_JSON, "w") as f:
#             f.write("")   # empty the file safely
#     except:
#         pass




#     # ====================================================
#     # APPLY ACTION
#     # ====================================================
#     if not done:
#         new_pos = pos + action_vec*0.1
#         print("not done yet, new_pos:", new_pos)
#         new_pos[2] = max(0.05, new_pos[2])
#         trans_field.setSFVec3f(new_pos.tolist())

#     else:
#         # Episode complete
#         print(f"[EPISODE] #{episode} ended: {term} | steps={step_count} | success={success}")
#         episode += 1

#         recent_sr = np.mean(success_history[-60:]) if len(success_history)>=40 else 0

#         if (current_stage < len(CURRIC)-1) and (recent_sr >= stage["target_sr"]):
#             current_stage += 1
#             json_write(CURRIC_JSON, {"stage":current_stage})
#             print(f"[CURRICULUM] → Stage {current_stage}")

#         robot.step(TIME_STEP*10)
#         reset_position()
