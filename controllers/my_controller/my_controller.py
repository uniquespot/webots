
import math
import random
import numpy as np
from controller import Robot, Motor, GPS, Gyro, InertialUnit, Camera, DistanceSensor, Keyboard
import pid_controller as pid
import cv2

import os

from controller import Emitter

FLYING_ALTITUDE = 0.00
LANDING_THRESHOLD = 0.05  # Altitude at which the drone should stop

# Create the Robot instance.
robot = Robot()
emitter = robot.getDevice('emitter')

# Get the time step of the current world.
timestep = 32
print(f"basic time step {timestep}")
# Initialize motors
m1_motor = robot.getDevice('m1_motor')
m2_motor = robot.getDevice('m2_motor')
m3_motor = robot.getDevice('m3_motor')
m4_motor = robot.getDevice('m4_motor')

for motor in [m1_motor, m2_motor, m3_motor, m4_motor]:
    motor.setPosition(float('inf'))
    motor.setVelocity(0.0)

# Initialize sensors
imu = robot.getDevice('inertial_unit')
imu.enable(timestep)
gps = robot.getDevice('gps')
gps.enable(timestep)
gyro = robot.getDevice('gyro')
gyro.enable(timestep)
camera = robot.getDevice('camera')
camera.enable(timestep)
range_front = robot.getDevice('range_front')
range_front.enable(timestep)
range_left = robot.getDevice('range_left')
range_left.enable(timestep)
range_back = robot.getDevice('range_back')
range_back.enable(timestep)
range_right = robot.getDevice('range_right')
range_right.enable(timestep)

keyboard = Keyboard()
keyboard.enable(timestep)

# Wait for 2 seconds
start_time = robot.getTime()
while robot.step(timestep) != -1:
    if robot.getTime() - start_time > 2.0:
        break

# Initialize variables
actual_state = {'roll': 0, 'pitch': 0, 'yaw_rate': 0, 'altitude': 0, 'vx': 0, 'vy': 0}
desired_state = {'roll': 0, 'pitch': 0, 'yaw_rate': 0, 'altitude': FLYING_ALTITUDE, 'vx': 0, 'vy': 0}
past_x_global = 0
past_y_global = 0
past_time = robot.getTime()

# Initialize PID gains
gains_pid = {
    'kp_att_y': 1,
    'kd_att_y': 0.5,
    'kp_att_rp': 0.5,
    'kd_att_rp': 0.1,
    'kp_vel_xy': 2,
    'kd_vel_xy': 0.5,
    'kp_z': 10,
    'ki_z': 5,
    'kd_z': 5
}


height_desired = 0
isLanding = 0
motor_power = {'m1': 0, 'm2': 0, 'm3': 0, 'm4': 0}
move_random = 0
print("\n")
print("====== Controls =======")
print("The Crazyflie can be controlled from your keyboard!")
print("All controllable movement is in body coordinates")
print("- Use the up, back, right and left button to move in the horizontal plane")
print("- Use Q and E to rotate around yaw")
print("- Use W and S to go up and down")
print("- Press L to land the drone")
print("- Press C to take a picture using the camera in the drone")
step_count = 0  
yawing = 0

output_folder = "crazyflie_images"
os.makedirs(output_folder, exist_ok=True)

isCapturing = False
image_count = 0

def captureImage():
    
    print("in capture")
    global image_count
    global output_folder  # Add this line to modify the global variable
    global isCapturing
    if isCapturing:
        return False
    isCapturing = True
    try:
        image = camera.getImage()
        if image:
            # Convert Webots image to OpenCV format
            img_array = np.frombuffer(image, np.uint8).reshape((camera.getHeight(), camera.getWidth(), 4))
            bgr_image = cv2.cvtColor(img_array, cv2.COLOR_BGRA2BGR)

            filename = os.path.join(output_folder, f"frame_1.png")
            cv2.imwrite(filename, bgr_image)
            print(f"Saved: {filename}")
            image_count += 1
            emitter.send(str("Start"))
            print("----> sent")

    except Exception as e:
        print(f"Exception while capturing image: {e}")
    isCapturing = False    

while robot.step(timestep) != -1:

    dt = robot.getTime() - past_time
    
    # print("curr height", height_desired)

    #print(f"alti {gps.getValues()[2]}")
    # Get measurements
    actual_state['roll'] = imu.getRollPitchYaw()[0]
    actual_state['pitch'] = imu.getRollPitchYaw()[1]
    actual_state['yaw_rate'] = gyro.getValues()[2]
    actual_state['altitude'] = gps.getValues()[2]
    x_global = gps.getValues()[0]
    vx_global = (x_global - past_x_global) / dt
    y_global = gps.getValues()[1]
    vy_global = (y_global - past_y_global) / dt

 
    actual_yaw = imu.getRollPitchYaw()[2]
    cosyaw = math.cos(actual_yaw)
    sinyaw = math.sin(actual_yaw)
    actual_state['vx'] = vx_global * cosyaw + vy_global * sinyaw
    actual_state['vy'] = -vx_global * sinyaw + vy_global * cosyaw

    # Control inputs
    forward_desired = 0
    sideways_desired = 0
    yaw_desired = 0
    height_diff_desired = 0

    key = keyboard.getKey()
    while key != -1:
        if key == Keyboard.UP:
            forward_desired = 0.5
        elif key == Keyboard.DOWN:
            forward_desired = -0.5
        elif key == Keyboard.RIGHT:
            sideways_desired = -0.5
        elif key == Keyboard.LEFT:
            sideways_desired = 0.5
        elif key == ord('Q'):
            yaw_desired = 1.0
        elif key == ord('E'):
            yaw_desired = -1.0
        elif key == ord('W'):
            height_diff_desired = 0.3
        elif key == ord('S'):
            height_diff_desired = -0.1
        elif key == ord('M'):
            move_random = 1
        elif key == ord('L'):
            isLanding = 1
        elif key == ord('C'):
            print("capturing")
            captureImage()
        key = keyboard.getKey()
    

    height_desired += height_diff_desired * dt


    if(isLanding):
       height_desired += -0.1 * dt
                
    if(isLanding and height_desired == LANDING_THRESHOLD):
       for motor in [m1_motor, m2_motor, m3_motor, m4_motor]:
           motor.setVelocity(0)
       isLanding = 0    
       
    if(range_front.getValue() <= 200):
        yaw_desired = 1.57
        forward_desired = 0
    
     # Implement random yaw movement every 10 steps
    random_yaw = 0
    if move_random:
        step_count += 1
        if yawing:
            random_yaw = 0.3
            forward_desired = 0
            if step_count%10 == 0:
                yawing = 0
        else:
             forward_desired = 0.5
             if step_count%10 == 0:
                yawing = 1

    yaw_desired += random_yaw
     
    desired_state['yaw_rate'] = yaw_desired
    desired_state['vx'] = forward_desired
    desired_state['vy'] = sideways_desired
    desired_state['altitude'] = height_desired
    
    # emitter.send(str("([1 , 0], [3, -2], [-3.5, -3.5], [1, 0])").encode('utf-8'))
    pid.pid_velocity_fixed_height_controller(actual_state, desired_state, gains_pid, dt, motor_power)
    
    m1_motor.setVelocity(-motor_power['m1'])
    m2_motor.setVelocity(motor_power['m2'])
    m3_motor.setVelocity(-motor_power['m3'])
    m4_motor.setVelocity(motor_power['m4'])

    past_time = robot.getTime()
    
    past_x_global = x_global
    past_y_global = y_global

robot.cleanup()
