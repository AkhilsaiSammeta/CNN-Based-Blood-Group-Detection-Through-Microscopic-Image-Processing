#!/bin/bash
# Setup script for Ubuntu - Blood Group Classifier Project

echo "=========================================="
echo "Blood Group Classifier - Ubuntu Setup"
echo "=========================================="

# Check if running on Ubuntu
if [ ! -f /etc/os-release ]; then
    echo "Warning: Cannot detect OS version"
else
    . /etc/os-release
    echo "Detected: $NAME $VERSION"
fi

# 1. Install system dependencies
echo ""
echo "[1/5] Installing system dependencies..."
sudo apt update
sudo apt install -y python3-venv python3-full python3-dev \
    build-essential libopencv-dev pkg-config \
    libhdf5-dev libatlas-base-dev gfortran

# 2. Create/activate virtual environment
echo ""
echo "[2/5] Setting up virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "Virtual environment created"
else
    echo "Virtual environment already exists"
fi

# Activate venv
source .venv/bin/activate

# 3. Upgrade pip
echo ""
echo "[3/5] Upgrading pip..."
pip install --upgrade pip setuptools wheel

# 4. Install Python dependencies
echo ""
echo "[4/5] Installing Python packages from requirements.txt..."
pip install -r requirements.txt

# 5. Verify installation
echo ""
echo "[5/5] Verifying installation..."
python3 -c "import cv2, numpy, sklearn, flask; print('✓ Core packages imported successfully')"

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment in the future:"
echo "  source .venv/bin/activate"
echo ""
echo "To train models:"
echo "  ./run_train.sh"
echo ""
echo "To run web app:"
echo "  ./run_web.sh"
echo ""
