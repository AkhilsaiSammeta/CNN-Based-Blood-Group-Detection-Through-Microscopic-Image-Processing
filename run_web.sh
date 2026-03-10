#!/bin/bash
# Run Flask web application

# Activate virtual environment
source .venv/bin/activate

# Check if models exist
if [ ! -d "artifacts" ] || [ -z "$(ls -A artifacts 2>/dev/null)" ]; then
    echo "=========================================="
    echo "Warning: No trained models found!"
    echo "=========================================="
    echo ""
    echo "You need to train models first."
    echo "Run: ./run_train.sh"
    echo ""
    read -p "Continue anyway? [y/N]: " confirm
    if [[ ! $confirm =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo "=========================================="
echo "Starting Blood Group Classifier Web App"
echo "=========================================="
echo ""
echo "Access the application at:"
echo "  http://127.0.0.1:5000"
echo ""
echo "Login credentials:"
echo "  Username: admin"
echo "  Password: admin"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run Flask app
python3 web/app.py
