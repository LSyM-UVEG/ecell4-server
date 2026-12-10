#!/bin/bash
echo "Installing E-Cell4 Backend on CentOS (User-Space Mode)..."

# Ensure python3 is available
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 could not be found."
    echo "Please ask your server administrator to install it."
    exit 1
fi

echo "Creating Conda environment for E-Cell4..."
# Create a conda environment named ecell4_env with Python 3.9
conda create -y -n ecell4_env python=3.9

echo "Activating Conda environment..."
source $HOME/miniconda/etc/profile.d/conda.sh
conda activate ecell4_env

echo "Installing E-Cell4 from official Conda channel..."
conda install -y -c lst ecell4

echo "Installing web server dependencies..."
pip install fastapi uvicorn pydantic

# Stop the server if it's already running
if [ -f server.pid ]; then
    old_pid=$(cat server.pid)
    if ps -p $old_pid > /dev/null; then
        echo "Stopping existing server (PID: $old_pid)..."
        kill $old_pid
        sleep 2
    fi
    rm server.pid
fi

echo "Starting the E-Cell4 backend server in the background..."
nohup python server.py > server.log 2>&1 &
echo $! > server.pid

echo ""
echo "========================================================="
echo "Installation & Startup Complete!"
echo "The server was launched in the background. Check server.log for startup status and the selected port."
echo " - Logs are being written to: server.log"
echo " - Process ID saved to: server.pid"
echo ""
echo "To stop the server at any time, run:"
echo "    kill \$(cat server.pid)"
echo "========================================================="
