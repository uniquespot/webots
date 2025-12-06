#!/mnt/fgd/webots/webots_hrl_aruco_curriculum/.venv/bin/python

"""
Gymnasium environment wrapper for Webots drone landing
Communicates with Webots controller via UDP
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import socket
import struct
import time

class WebotsLandingEnv(gym.Env):
    """RL Environment for precision drone landing with ArUco detection"""
    
    def __init__(self, tx_port=61001, rx_port=62001):
        super().__init__()
        
        self.tx_port = tx_port  # env -> sim
        self.rx_port = rx_port  # sim -> env
        
        # Observation space: [dx, dy, z_rel, yaw_err, visible]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, 0.0, -np.pi, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 60.0, np.pi, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Action space: [delta_x, delta_y, delta_z, delta_yaw]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Setup UDP sockets
        self.sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_rx.bind(("127.0.0.1", rx_port))
        self.sock_rx.settimeout(5.0)
        
        self.current_obs = None
        self.current_reward = 0.0
        self.current_done = False
        self.current_info = {}
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Send reset command
        reset_cmd = struct.pack('I', 0xFFFFFFFF)
        self.sock_tx.sendto(reset_cmd, ("127.0.0.1", self.tx_port))
        
        # Wait for first observation after reset
        time.sleep(0.1)
        obs, _, _, info = self._receive_state()
        
        return obs, info
    
    def step(self, action):
        # Send action to Webots
        action_data = struct.pack('4f', *action)
        self.sock_tx.sendto(action_data, ("127.0.0.1", self.tx_port))
        
        # Receive state from Webots
        obs, reward, done, info = self._receive_state()
        
        truncated = False
        return obs, reward, done, truncated, info
    
    def _receive_state(self):
        """Receive observation, reward, done, info from Webots"""
        try:
            data, _ = self.sock_rx.recvfrom(1024)
            if len(data) == 44:  # 11 floats * 4 bytes
                values = struct.unpack('11f', data)
                obs = np.array(values[:5], dtype=np.float32)
                reward = values[5]
                done = bool(values[6])
                info = {
                    'success': values[7],
                    'altitude': values[8],
                    'pixel_error': values[9],
                    'visible': values[10]
                }
                return obs, reward, done, info
        except socket.timeout:
            print("WARNING: Timeout waiting for Webots state")
        
        # Return default values if communication fails
        return (
            np.zeros(5, dtype=np.float32),
            0.0,
            True,
            {'success': 0.0, 'altitude': 0.0, 'pixel_error': 0.0, 'visible': 0.0}
        )
    
    def close(self):
        self.sock_tx.close()
        self.sock_rx.close()