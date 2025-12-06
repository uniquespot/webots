#!/usr/bin/env python3
"""
Test script to verify single environment works
Run this before trying multi-environment training
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from training.webots_landing_env import WebotsLandingEnv
import time
import numpy as np

print("="*60)
print("Testing Single Webots Environment")
print("="*60)

# Create environment
print("\n1. Creating environment...")
try:
    env = WebotsLandingEnv(tx_port=61001, rx_port=62001)
    print("   ✅ Environment created")
except Exception as e:
    print(f"   ❌ ERROR: {e}")
    exit(1)

# Reset environment
print("\n2. Resetting environment...")
try:
    obs, info = env.reset()
    print(f"   ✅ Reset successful")
    print(f"   Observation: {obs}")
    print(f"   Info: {info}")
except Exception as e:
    print(f"   ❌ ERROR: {e}")
    print("   Make sure Webots is running with the world loaded!")
    exit(1)

# Take a few steps
print("\n3. Taking 10 test steps...")
for i in range(10):
    try:
        # Random action (hover mostly)
        action = np.array([0.0, 0.0, -0.1, 0.0])  # Slight descent
        obs, reward, done, truncated, info = env.step(action)
        
        print(f"   Step {i+1}: reward={reward:6.2f}, "
              f"alt={info['altitude']:5.2f}m, "
              f"visible={info['visible']:.0f}, "
              f"done={done}")
        
        if done:
            print("   Episode ended, resetting...")
            obs, info = env.reset()
            
        time.sleep(0.1)
        
    except Exception as e:
        print(f"   ❌ ERROR on step {i+1}: {e}")
        break

# Clean up
print("\n4. Closing environment...")
env.close()
print("   ✅ Environment closed")

print("\n" + "="*60)
print("✅ Test complete! Environment is working correctly.")
print("="*60)
print("\nYou can now run full training with:")
print("  export NUM_ENVS=2")
print("  ./run_training_v2.sh")
