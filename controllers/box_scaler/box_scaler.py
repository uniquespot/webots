# from controller import Supervisor

# robot = Supervisor()
# timestep = int(robot.getBasicTimeStep())

# # Get object references
# drone = robot.getFromDef("DRONE")
# box = robot.getFromDef("BOX")

# print("Drone node:", drone)
# print("Box node:", box)

# box_size_field = box.getField("size")
# drone_pos_field = drone.getField("translation")

# # Constants
# MIN_H = 1.0
# MAX_H = 10.0

# MIN_SIZE = 0.01
# MAX_SIZE = 1.0
# Z_SIZE = 0.01

# while robot.step(timestep) != -1:
#     # get drone height
#     pos = drone_pos_field.getSFVec3f()
#     height = pos[2]

#     # clamp height
#     if height < MIN_H:
#         height = MIN_H
#     if height > MAX_H:
#         height = MAX_H

#     # map height
#     t = (height - MIN_H) / (MAX_H - MIN_H)
#     current_size = MIN_SIZE + t * (MAX_SIZE - MIN_SIZE)

#     # apply size
#     box_size_field.setSFVec3f([current_size, current_size, Z_SIZE])

#     # log in console
#     print(f"[LOG] height={height:.3f} m | size={current_size:.4f}")


from controller import Supervisor

robot = Supervisor()

# Time step
timestep = int(robot.getBasicTimeStep())

# Get nodes
box = robot.getFromDef("ARUCO_BOX")
drone = robot.getFromDef("box_drone")

if box is None:
    print("[ERROR] ARUCO_BOX DEF not found!")
    exit()

if drone is None:
    print("[ERROR] DRONE DEF not found!")
    exit()

# Size field of the static ArUco box
size_field = box.getField("size")

# Base size (starting box size)
BASE_SIZE = 0.04

# Min/max scale for stable Webots rendering
MIN_SCALE = 0.05    
MAX_SCALE = 1.00

print("[INFO] box_scaler supervisor started")

while robot.step(timestep) != -1:
    # Read drone height (Z world coordinate)
    drone_pos = drone.getPosition()
    drone_height = drone_pos[2]

    # Convert height -> box size
    # Example: at 1 meter height → size 0.04
    #          at 2 meters → size 0.08
    if drone_height<=3.0:
        scale = 0.02
    elif drone_height<=5.0:
        scale =0.05
    else:
        scale = 1.0

    # Clamp values
    if scale < MIN_SCALE:
        scale = MIN_SCALE
    elif scale > MAX_SCALE:
        scale = MAX_SCALE

    # Apply scaled size
    size_field.setSFVec3f([scale, scale, 0.01])

    # Debug log
    # print(f"[LOG] Drone height={drone_height:.3f} m | Box scale={scale:.4f}")
