# Blood Group Classifier - Ubuntu Setup Guide

## Quick Start (First Time Setup)

### 1. Make scripts executable
```bash
chmod +x setup_ubuntu.sh run_train.sh run_web.sh run_report.sh
```

### 2. Run setup
```bash
./setup_ubuntu.sh
```

This will:
- Install system dependencies (requires sudo)
- Create virtual environment in `.venv/`
- Install all Python packages
- Verify installation

---

## Daily Usage

### Activate Virtual Environment
```bash
source .venv/bin/activate
```

You'll see `(.venv)` in your terminal prompt.

### Train Models
```bash
./run_train.sh
```

Choose from:
1. SVM (Standard)
2. Firefly-optimized SVM (Recommended)
3. Deep Neural Network
4. Random Forest

### Run Web Application
```bash
./run_web.sh
```

Access at: http://127.0.0.1:5000
- Username: `admin`
- Password: `admin`

### Generate Report
```bash
./run_report.sh
```

---

## Manual Commands

If you prefer manual control:

```bash
# Activate environment
source .venv/bin/activate

# Train specific model
python3 train_new_models.py --model-type firefly_svm

# Run web app
python3 web/app.py

# Generate report
python3 generate_blood_group_report.py

# Deactivate environment when done
deactivate
```

---

## Troubleshooting

### Python version issues
Your system has Python 3.12.3, which is compatible.

### Missing system packages
```bash
sudo apt install python3-dev build-essential libopencv-dev
```

### Virtual environment issues
```bash
# Remove and recreate
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### OpenCV issues
```bash
sudo apt install python3-opencv
# or in venv:
pip install opencv-python-headless
```

---

## Project Structure

```
Files/
├── .venv/                 # Virtual environment (created by setup)
├── artifacts/             # Trained models
├── dataset/               # Training images and labels
├── web/                   # Flask web application
├── src/                   # Core classifier code
├── requirements.txt       # Python dependencies
├── train_new_models.py    # Training script
├── run_train.sh          # Training helper (Ubuntu)
├── run_web.sh            # Web app helper (Ubuntu)
└── setup_ubuntu.sh       # Setup script (Ubuntu)
```

---

## Important Notes

### Virtual Environment Best Practices

✅ **DO:**
- Always activate venv before running Python scripts
- Install packages inside venv only
- Keep venv in `.gitignore`

❌ **DON'T:**
- Install packages globally with `sudo pip`
- Run Python scripts without activating venv
- Commit `.venv/` to git

### System Protection

Ubuntu 24.04 uses **externally-managed-environment** protection.
This prevents breaking system Python.

Always use virtual environments for AI/ML work!

---

## Performance Tips

### Use GPU (if available)
The code will automatically use GPU if available.

Check GPU:
```bash
python3 -c "import cv2; print(cv2.cuda.getCudaEnabledDeviceCount())"
```

### Optimize for CPU
If training is slow, consider:
- Reduce image size in configs
- Use fewer estimators for Random Forest
- Reduce Firefly population/generations

---

## Next Steps

1. ✅ Run `./setup_ubuntu.sh`
2. ✅ Prepare your dataset in `dataset/labels.csv`
3. ✅ Train models with `./run_train.sh`
4. ✅ Test web app with `./run_web.sh`
5. ✅ Generate report with `./run_report.sh`

---

## Support

For issues specific to:
- **Ubuntu/Linux**: Check this README_UBUNTU.md
- **General usage**: Check README.md
- **Advanced algorithms**: Check ADVANCED_ALGORITHMS.md
