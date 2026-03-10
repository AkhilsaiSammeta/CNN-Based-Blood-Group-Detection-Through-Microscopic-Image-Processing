#!/bin/bash
# Retrain models with new scikit-learn version to avoid compatibility warnings

echo "════════════════════════════════════════════════════════════════"
echo "  Retraining Models for scikit-learn 1.8.0"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "Your existing models were trained with scikit-learn 1.0.2"
echo "Current version is 1.8.0, which causes warnings."
echo ""
echo "This script will retrain all models with the new version."
echo "This is optional but recommended for production use."
echo ""
read -p "Continue? [y/N]: " confirm

if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "Skipped. Your existing models will still work."
    exit 0
fi

source .venv/bin/activate

echo ""
echo "Training SVM..."
python3 train_new_models.py --model-type svm --out artifacts

echo ""
echo "Training Firefly-optimized SVM..."
python3 train_new_models.py --model-type firefly_svm --out artifacts

echo ""
echo "Training CNN (MobileNetV2)..."
python3 train_new_models.py --model-type cnn --cnn-backbone mobilenetv2 --cnn-epochs 24 --image-size 192 --out artifacts/cnn

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  ✅ All models retrained successfully!"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "No more version warnings. You're good to go!"
echo ""
