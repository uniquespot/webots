"""
Webots controller for RL-based drone landing
Supervisor: controls drone pose + ArUco box scaling
Receives high-level delta commands, converts to attitude/thrust via PID
"""
from controller import Supervisor
import numpy as np
import cv2
import socket
import struct
import math
import os

# Constants
TIME_STEP = 8
ARUCO_SIZE_M = 0.40  # 400mm marker
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)

# PID gains for position control
Kp_pos = 0.8
Kd_pos = 0.3
Kp_yaw = 1.0

# Altitude PID
Kp_alt = 8.0
Ki_alt = 1.0
Kd_alt = 4.0

# Attitude limits
MAX_TILT = math.radians(15)
BASE_THRUST = 5.2  # Adjusted for 0.5kg drone
MAX_THRUST = 8.0
MIN_THRUST = 2.0

# UDP ports from environment
TX_PORT = int(os.getenv("HRL_TX_PORT", "61001"))
RX_PORT = int(os.getenv("HRL_RX_PORT", "62001"))

# === Supervisor robot ===
robot = Supervisor()

# === Devices on Crazyflie ===
cam = robot.getDevice("camera")
cam.enable(TIME_STEP)

imu = robot.getDevice("inertial_unit")
imu.enable(TIME_STEP)

# gyro = robot.getDevice("gyro")
# gyro.enable(TIME_STEP)

# acc = robot.getDevice("acc")
# acc.enable(TIME_STEP)

gps = robot.getDevice("gps")
gps.enable(TIME_STEP)

# === Scene nodes (Supervisor-only) ===
# This controller IS the DRONE, so getSelf() works.
drone_node = robot.getSelf()

# Static ArUco box (DEF BOX StaticArucoBox { ... })
box_node = robot.getFromDef("BOX")
if box_node is None:
    print("[WARN] BOX DEF not found – box scaling disabled.")
    size_field = None
else:
    size_field = box_node.getField("size")

# Camera intrinsics (SIYI A8 Mini 4:3 @ 81° HFOV)
w, h = cam.getWidth(), cam.getHeight()
hfov = 1.41372  # 81° in radians
fx = 0.5 * w / math.tan(hfov / 2)
fy = fx
cx, cy = w / 2.0, h / 2.0
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
dist = np.zeros(5, dtype=np.float32)

# UDP sockets
sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock_rx.bind(("127.0.0.1", RX_PORT))
sock_rx.setblocking(False)

# State variables
alt_i = 0.0
target_pos = np.array([0.0, 10.0, 0.0])
prev_pos = np.array([0.0, 10.0, 0.0])

# Control state
step_count = 0
episode_done = False

# Box scaling parameters
BASE_BOX_SIZE = 0.04
MIN_BOX_SCALE = 0.05
MAX_BOX_SCALE = 1.0

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def apply_thrust(roll, pitch, thrust, yaw_rate):
    """Apply thrust and attitude to drone by directly editing pose."""
    drone_node.resetPhysics()

    trans_field = drone_node.getField("translation")
    rot_field = drone_node.getField("rotation")

    current_pos = np.array(trans_field.getSFVec3f())
    current_rot = rot_field.getSFRotation()

    dt = TIME_STEP / 1000.0

    # Very simple physics: vertical thrust vs gravity
    vy = thrust - 9.81

    # Horizontal motion from tilt
    vx = -pitch * 3.0   # forward/back
    vz = roll * 3.0     # left/right

    new_pos = current_pos + np.array([vz, vy, vx]) * dt
    new_pos[1] = max(0.0, new_pos[1])  # don't go under ground

    trans_field.setSFVec3f(new_pos.tolist())

    axis, angle = current_rot[:3], current_rot[3]
    new_angle = angle + yaw_rate * dt
    rot_field.setSFRotation([0, 1, 0, new_angle])

def send_obs(obs, reward, done, info):
    """Send observation to training script"""
    data = struct.pack(
        '11f',
        *obs, reward, float(done),
        info['success'], info['altitude'],
        info['pixel_error'], info['visible']
    )
    sock_tx.sendto(data, ("127.0.0.1", TX_PORT))

def receive_action():
    """Receive action from training script"""
    try:
        data, _ = sock_rx.recvfrom(1024)
        if len(data) == 16:  # 4 floats
            action = struct.unpack('4f', data)
            return np.array(action)
        elif len(data) == 4:  # Reset command
            cmd = struct.unpack('I', data)[0]
            if cmd == 0xFFFFFFFF:
                return "RESET"
    except BlockingIOError:
        pass
    return None

def reset_drone():
    """Reset drone to random start position"""
    global target_pos, prev_pos, alt_i, step_count, episode_done

    max_height = float(os.getenv("HRL_MAX_HEIGHT", "50.0"))
    min_height = float(os.getenv("HRL_MIN_HEIGHT", "5.0"))
    lateral_max = float(os.getenv("HRL_LATERAL_MAX", "8.0"))

    start_height = np.random.uniform(min_height, max_height)
    start_x = np.random.uniform(-lateral_max, lateral_max)
    start_z = np.random.uniform(-lateral_max, lateral_max)

    trans_field = drone_node.getField("translation")
    rot_field = drone_node.getField("rotation")

    trans_field.setSFVec3f([start_x, start_height, start_z])
    rot_field.setSFRotation([0, 1, 0, np.random.uniform(-math.pi, math.pi)])

    target_pos = np.array([start_x, start_height, start_z])
    prev_pos = target_pos.copy()
    alt_i = 0.0
    step_count = 0
    episode_done = False

    print(f"Reset: height={start_height:.1f}m, pos=({start_x:.1f}, {start_z:.1f})")

print(f"Controller ready. TX:{TX_PORT} RX:{RX_PORT}")
reset_drone()

while robot.step(TIME_STEP) != -1:
    raw = cam.getImage()
    if raw is None:
        print("[WARN] Camera image not ready.")
        continue
    # === Drone state ===
    pos = np.array(gps.getValues())
    alt = pos[1]

    # === Box scaling based on altitude ===
    if size_field is not None:
        if alt <= 3.0:
            scale = 0.02
        elif alt <= 5.0:
            scale = 0.05
        else:
            scale = 1.0

        # clamp & apply
        scale = clamp(scale, MIN_BOX_SCALE, MAX_BOX_SCALE)
        size_field.setSFVec3f([scale, scale, 0.01])

    # === Camera image ===
    img = np.frombuffer(cam.getImage(), dtype=np.uint8)
    img = img.reshape((h, w, 4))[:, :, :3]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    corners, ids, _ = detector.detectMarkers(gray)

    marker_visible = False
    dx = dy = yaw_err = 0.0
    pixel_error = 0.0

    if ids is not None and 0 in ids.flatten():
        marker_visible = True
        idx = np.where(ids.flatten() == 0)[0][0]
        pts = corners[idx][0]
        center = pts.mean(axis=0)

        dx = (center[0] - cx) / cx
        dy = (center[1] - cy) / cy
        pixel_error = np.sqrt(dx**2 + dy**2)

        rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners[idx], ARUCO_SIZE_M, K, dist
        )
        yaw_err = rvec[0, 0, 1]

    z_rel = alt
    obs = np.array([dx, dy, z_rel, yaw_err, float(marker_visible)], dtype=np.float32)

    alignment_error = pixel_error if marker_visible else 1.0
    reward = (
        -5.0 * alignment_error
        - 1.0 * abs(yaw_err)
        + 0.5 * float(marker_visible)
        - 0.05
    )

    done = False
    success = 0.0
    if alt < 0.15 and marker_visible and alignment_error < 0.05:
        reward += 25.0
        success = 1.0
        done = True
    elif alt < 0.05:
        reward -= 10.0
        done = True
    elif step_count > 1000:
        done = True

    info = {
        'success': success,
        'altitude': alt,
        'pixel_error': pixel_error,
        'visible': float(marker_visible)
    }
    send_obs(obs, reward, done, info)

    action = receive_action()
    if action == "RESET":
        reset_drone()
        continue
    elif action is None:
        action = np.array([0.0, 0.0, 0.0, 0.0])

    delta_x, delta_y, delta_z, delta_yaw = action

    target_pos[0] += delta_x * 0.2
    target_pos[2] += delta_y * 0.2
    target_pos[1] += delta_z * 0.5
    target_pos[1] = max(0.1, target_pos[1])

    pos_err = target_pos - pos
    vel = (pos - prev_pos) / (TIME_STEP / 1000.0)

    pitch_cmd = clamp(Kp_pos * pos_err[2] + Kd_pos * vel[2], -MAX_TILT, MAX_TILT)
    roll_cmd = clamp(Kp_pos * pos_err[0] + Kd_pos * vel[0], -MAX_TILT, MAX_TILT)

    alt_err = target_pos[1] - alt
    alt_i += alt_err * (TIME_STEP / 1000.0)
    alt_i = clamp(alt_i, -1.0, 1.0)
    alt_d = -vel[1]

    thrust = BASE_THRUST + (Kp_alt * alt_err + Ki_alt * alt_i + Kd_alt * alt_d)
    thrust = clamp(thrust, MIN_THRUST, MAX_THRUST)

    yaw_rate = clamp(Kp_yaw * delta_yaw, -1.0, 1.0)

    apply_thrust(roll_cmd, pitch_cmd, thrust, yaw_rate)

    prev_pos = pos.copy()
    step_count += 1

    if done and not episode_done:
        episode_done = True
        print(f"Episode end: success={success}, alt={alt:.2f}, steps={step_count}")








































































# Webots controller for RL-based drone landing
# Receives high-level delta commands, converts to attitude/thrust via PID
# """
# from controller import Robot, Supervisor
# import numpy as np
# import cv2
# import socket
# import struct
# import math
# import os

# # Constants
# TIME_STEP = 8
# ARUCO_SIZE_M = 0.40  # 400mm marker
# ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
# PARAMS = cv2.aruco.DetectorParameters()
# detector = cv2.aruco.ArucoDetector(ARUCO_DICT, PARAMS)

# # PID gains for position control
# Kp_pos = 0.8
# Kd_pos = 0.3
# Kp_yaw = 1.0

# # Altitude PID
# Kp_alt = 8.0
# Ki_alt = 1.0
# Kd_alt = 4.0

# # Attitude limits
# MAX_TILT = math.radians(15)
# BASE_THRUST = 5.2  # Adjusted for 0.5kg drone
# MAX_THRUST = 8.0
# MIN_THRUST = 2.0

# # UDP ports from environment
# TX_PORT = int(os.getenv("HRL_TX_PORT", "61001"))
# RX_PORT = int(os.getenv("HRL_RX_PORT", "62001"))

# # Initialize robot
# robot = Supervisor()

# # Get devices
# cam = robot.getDevice("camera")
# cam.enable(TIME_STEP)
# imu = robot.getDevice("inertial_unit")
# imu.enable(TIME_STEP)
# gyro = robot.getDevice("gyro")
# gyro.enable(TIME_STEP)
# acc = robot.getDevice("acc")
# acc.enable(TIME_STEP)
# gps = robot.getDevice("gps")
# gps.enable(TIME_STEP)

# # Get drone node for reset
# drone_node = robot.getFromDef("DRONE") or robot.getSelf()

# # Camera intrinsics (SIYI A8 Mini 4:3 @ 81° HFOV)
# w, h = cam.getWidth(), cam.getHeight()
# hfov = 1.41372  # 81° in radians
# fx = 0.5 * w / math.tan(hfov / 2)
# fy = fx
# cx, cy = w / 2.0, h / 2.0
# K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
# dist = np.zeros(5, dtype=np.float32)

# # UDP sockets
# sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# sock_rx.bind(("127.0.0.1", RX_PORT))
# sock_rx.setblocking(False)

# # State variables
# alt_i = 0.0
# target_pos = np.array([0.0, 10.0, 0.0])
# prev_pos = np.array([0.0, 10.0, 0.0])

# # Control state
# step_count = 0
# episode_done = False

# def clamp(v, lo, hi):
#     return max(lo, min(hi, v))

# def apply_thrust(roll, pitch, thrust, yaw_rate):
#     """Apply thrust and attitude to drone physics"""
#     # Simple force application (simplified quadrotor dynamics)
#     trans_field = drone_node.getField("translation")
#     rot_field = drone_node.getField("rotation")
    
#     current_pos = np.array(trans_field.getSFVec3f())
#     current_rot = rot_field.getSFRotation()
    
#     # Convert to Euler for simplicity
#     dt = TIME_STEP / 1000.0
    
#     # Apply vertical thrust
#     vy = thrust - 9.81  # gravity compensation
    
#     # Apply horizontal forces based on tilt
#     vx = -pitch * 3.0  # pitch forward = move forward (negative z in Webots)
#     vz = roll * 3.0    # roll right = move right (positive x in Webots)
    
#     # Update position
#     new_pos = current_pos + np.array([vz, vy, vx]) * dt
#     new_pos[1] = max(0.0, new_pos[1])  # don't go below ground
    
#     trans_field.setSFVec3f(new_pos.tolist())
    
#     # Update yaw
#     axis, angle = current_rot[:3], current_rot[3]
#     new_angle = angle + yaw_rate * dt
#     rot_field.setSFRotation([0, 1, 0, new_angle])

# def send_obs(obs, reward, done, info):
#     """Send observation to training script"""
#     # Pack: 5 obs + reward + done + 4 info = 11 floats
#     data = struct.pack('11f', *obs, reward, float(done), 
#                        info['success'], info['altitude'], 
#                        info['pixel_error'], info['visible'])
#     sock_tx.sendto(data, ("127.0.0.1", TX_PORT))

# def receive_action():
#     """Receive action from training script"""
#     try:
#         data, _ = sock_rx.recvfrom(1024)
#         if len(data) == 16:  # 4 floats
#             action = struct.unpack('4f', data)
#             return np.array(action)
#         elif len(data) == 4:  # Reset command
#             cmd = struct.unpack('I', data)[0]
#             if cmd == 0xFFFFFFFF:
#                 return "RESET"
#     except BlockingIOError:
#         pass
#     return None

# def reset_drone():
#     """Reset drone to random start position"""
#     global target_pos, prev_pos, alt_i, step_count, episode_done
    
#     # Random starting position
#     max_height = float(os.getenv("HRL_MAX_HEIGHT", "50.0"))
#     min_height = float(os.getenv("HRL_MIN_HEIGHT", "5.0"))
#     lateral_max = float(os.getenv("HRL_LATERAL_MAX", "8.0"))
    
#     start_height = np.random.uniform(min_height, max_height)
#     start_x = np.random.uniform(-lateral_max, lateral_max)
#     start_z = np.random.uniform(-lateral_max, lateral_max)
    
#     trans_field = drone_node.getField("translation")
#     rot_field = drone_node.getField("rotation")
    
#     trans_field.setSFVec3f([start_x, start_height, start_z])
#     rot_field.setSFRotation([0, 1, 0, np.random.uniform(-math.pi, math.pi)])
    
#     target_pos = np.array([start_x, start_height, start_z])
#     prev_pos = target_pos.copy()
#     alt_i = 0.0
#     step_count = 0
#     episode_done = False
    
#     print(f"Reset: height={start_height:.1f}m, pos=({start_x:.1f}, {start_z:.1f})")

# # Main control loop
# print(f"Controller ready. TX:{TX_PORT} RX:{RX_PORT}")
# reset_drone()

# while robot.step(TIME_STEP) != -1:
#     # Get current state
#     pos = np.array(gps.getValues())
#     alt = pos[1]
    
#     # Get camera image
#     img = np.frombuffer(cam.getImage(), dtype=np.uint8)
#     img = img.reshape((h, w, 4))[:, :, :3]  # RGB
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
#     # Detect ArUco
#     corners, ids, _ = detector.detectMarkers(gray)
    
#     marker_visible = False
#     dx, dy, yaw_err = 0.0, 0.0, 0.0
#     pixel_error = 0.0
    
#     if ids is not None and 0 in ids.flatten():
#         marker_visible = True
#         idx = np.where(ids.flatten() == 0)[0][0]
#         pts = corners[idx][0]
#         center = pts.mean(axis=0)
        
#         # Pixel error (normalized)
#         dx = (center[0] - cx) / cx
#         dy = (center[1] - cy) / cy
#         pixel_error = np.sqrt(dx**2 + dy**2)
        
#         # Estimate pose for yaw
#         rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
#             corners[idx], ARUCO_SIZE_M, K, dist
#         )
#         yaw_err = rvec[0, 0, 1]  # Simplified yaw error
    
#     # Create observation
#     z_rel = alt
#     obs = np.array([dx, dy, z_rel, yaw_err, float(marker_visible)], dtype=np.float32)
    
#     # Compute reward
#     alignment_error = pixel_error if marker_visible else 1.0
#     reward = (
#         -5.0 * alignment_error
#         - 1.0 * abs(yaw_err)
#         + 0.5 * float(marker_visible)
#         - 0.05  # time penalty
#     )
    
#     # Check success/failure
#     done = False
#     success = 0.0
#     if alt < 0.15 and marker_visible and alignment_error < 0.05:
#         reward += 25.0
#         success = 1.0
#         done = True
#     elif alt < 0.05:  # crashed without alignment
#         reward -= 10.0
#         done = True
#     elif step_count > 1000:  # timeout
#         done = True
    
#     # Send observation
#     info = {
#         'success': success,
#         'altitude': alt,
#         'pixel_error': pixel_error,
#         'visible': float(marker_visible)
#     }
#     send_obs(obs, reward, done, info)
    
#     # Receive action
#     action = receive_action()
#     if action == "RESET":
#         reset_drone()
#         continue
#     elif action is None:
#         action = np.array([0.0, 0.0, 0.0, 0.0])  # hover
    
#     # Apply action (delta x, y, z, yaw)
#     delta_x, delta_y, delta_z, delta_yaw = action
    
#     # Update target position
#     target_pos[0] += delta_x * 0.2  # scale deltas
#     target_pos[2] += delta_y * 0.2
#     target_pos[1] += delta_z * 0.5
#     target_pos[1] = max(0.1, target_pos[1])  # don't target below ground
    
#     # PID control to reach target
#     pos_err = target_pos - pos
#     vel = (pos - prev_pos) / (TIME_STEP / 1000.0)
    
#     # Horizontal control (pitch/roll)
#     pitch_cmd = clamp(Kp_pos * pos_err[2] + Kd_pos * vel[2], -MAX_TILT, MAX_TILT)
#     roll_cmd = clamp(Kp_pos * pos_err[0] + Kd_pos * vel[0], -MAX_TILT, MAX_TILT)
    
#     # Altitude control
#     alt_err = target_pos[1] - alt
#     alt_i += alt_err * (TIME_STEP / 1000.0)
#     alt_i = clamp(alt_i, -1.0, 1.0)
#     alt_d = -vel[1]
    
#     thrust = BASE_THRUST + (Kp_alt * alt_err + Ki_alt * alt_i + Kd_alt * alt_d)
#     thrust = clamp(thrust, MIN_THRUST, MAX_THRUST)
    
#     # Yaw control
#     yaw_rate = clamp(Kp_yaw * delta_yaw, -1.0, 1.0)
    
#     # Apply controls
#     apply_thrust(roll_cmd, pitch_cmd, thrust, yaw_rate)
    
#     prev_pos = pos.copy()
#     step_count += 1
    
#     if done and not episode_done:
#         episode_done = True
#         print(f"Episode end: success={success}, alt={alt:.2f}, steps={step_count}")