#!/bin/bash
# Quick check script - verifies environment is ready

echo "=========================================="
echo "Blood Group Classifier - System Check"
echo "=========================================="
echo ""

# Check Python
echo "[1/6] Checking Python..."
python3 --version
if [ $? -eq 0 ]; then
    echo "✓ Python 3 installed"
else
    echo "✗ Python 3 not found"
    exit 1
fi

# Check virtual environment
echo ""
echo "[2/6] Checking virtual environment..."
if [ -d ".venv" ]; then
    echo "✓ Virtual environment exists"
else
    echo "✗ Virtual environment not found"
    echo "  Run: ./setup_ubuntu.sh"
    exit 1
fi

# Activate and check packages
echo ""
echo "[3/6] Checking installed packages..."
source .venv/bin/activate

REQUIRED_PACKAGES=("numpy" "pandas" "opencv-python" "scikit-learn" "flask")
MISSING=0

for pkg in "${REQUIRED_PACKAGES[@]}"; do
    if pip show "$pkg" &>/dev/null; then
        echo "✓ $pkg"
    else
        echo "✗ $pkg (missing)"
        MISSING=1
    fi
done

if [ $MISSING -eq 1 ]; then
    echo ""
    echo "Some packages are missing."
    echo "Run: ./setup_ubuntu.sh"
    exit 1
fi

# Check dataset
echo ""
echo "[4/6] Checking dataset..."
if [ -f "dataset/labels.csv" ]; then
    LINE_COUNT=$(wc -l < dataset/labels.csv)
    echo "✓ dataset/labels.csv exists ($LINE_COUNT lines)"
else
    echo "⚠ dataset/labels.csv not found"
    echo "  Create this file before training"
fi

# Check models
echo ""
echo "[5/6] Checking trained models..."
if [ -d "artifacts" ] && [ -n "$(ls -A artifacts 2>/dev/null)" ]; then
    echo "✓ Trained models found:"
    ls -1 artifacts/
else
    echo "⚠ No trained models found"
    echo "  Run: ./run_train.sh"
fi

# Check scripts
echo ""
echo "[6/6] Checking run scripts..."
SCRIPTS=("run_train.sh" "run_web.sh" "run_report.sh")
for script in "${SCRIPTS[@]}"; do
    if [ -x "$script" ]; then
        echo "✓ $script"
    else
        echo "✗ $script (not executable)"
    fi
done

echo ""
echo "=========================================="
echo "System Check Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Train models:    ./run_train.sh"
echo "  2. Run web app:     ./run_web.sh"
echo "  3. Generate report: ./run_report.sh"
echo ""
