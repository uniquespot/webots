#!/bin/bash

# Cleanup script to free ports used by training
# Run this before starting training if you get "Address already in use" errors

echo "🧹 Cleaning up ports used by drone training..."
echo ""

# Default port range
START_TX=${START_TX:-61001}
START_RX=${START_RX:-62001}
NUM_ENVS=${NUM_ENVS:-4}

# Kill any processes using these ports
for i in $(seq 0 $((NUM_ENVS - 1))); do
    TX_PORT=$((START_TX + i))
    RX_PORT=$((START_RX + i))
    
    echo "Checking ports: TX=$TX_PORT, RX=$RX_PORT"
    
    # Find and kill processes using these ports (Linux)
    fuser -k ${TX_PORT}/udp 2>/dev/null
    fuser -k ${RX_PORT}/udp 2>/dev/null
    
    # Alternative using lsof (if fuser not available)
    # PID=$(lsof -ti udp:${TX_PORT} 2>/dev/null)
    # if [ ! -z "$PID" ]; then
    #     echo "  Killing PID $PID on port $TX_PORT"
    #     kill -9 $PID 2>/dev/null
    # fi
    
    # PID=$(lsof -ti udp:${RX_PORT} 2>/dev/null)
    # if [ ! -z "$PID" ]; then
    #     echo "  Killing PID $PID on port $RX_PORT"
    #     kill -9 $PID 2>/dev/null
    # fi
done

# Also clean up Webots communication ports
for i in $(seq 0 $((NUM_ENVS - 1))); do
    WEBOTS_PORT=$((1234 + i * 10))
    echo "Checking Webots port: $WEBOTS_PORT"
    fuser -k ${WEBOTS_PORT}/tcp 2>/dev/null
done

echo ""
echo "✅ Port cleanup complete!"
echo ""
echo "You can now run training with:"
echo "  ./run_training.sh"
