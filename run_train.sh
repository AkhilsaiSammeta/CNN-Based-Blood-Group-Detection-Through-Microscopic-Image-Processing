#!/bin/bash
# Train blood group classifier models

# Activate virtual environment
source .venv/bin/activate

# Check if dataset exists
if [ ! -f "dataset/labels.csv" ]; then
    echo "Error: dataset/labels.csv not found!"
    echo "Please ensure your dataset is properly set up."
    exit 1
fi

echo "=========================================="
echo "Training Blood Group Classifier Models"
echo "=========================================="
echo ""
echo "Choose model type:"
echo "  1) SVM (Standard)"
echo "  2) Firefly-optimized SVM (Recommended)"
echo "  3) Convolutional Neural Network (CNN / MobileNetV2)"
echo "  4) Random Forest"
echo ""
read -p "Enter choice [1-4]: " choice

case $choice in
    1)
        echo "Training SVM model..."
        python3 train_new_models.py --model-type svm
        ;;
    2)
        echo "Training Firefly-optimized SVM..."
        python3 train_new_models.py --model-type firefly_svm
        ;;
    3)
        echo "Training CNN (MobileNetV2 backbone)..."
        python3 train_new_models.py --model-type cnn --cnn-backbone mobilenetv2 --cnn-epochs 24 --image-size 192
        ;;
    4)
        echo "Training Random Forest..."
        python3 train_new_models.py --model-type rf
        ;;
    *)
        echo "Invalid choice. Defaulting to Firefly-SVM..."
        python3 train_new_models.py --model-type firefly_svm
        ;;
esac

echo ""
echo "=========================================="
echo "Training Complete!"
echo "Models saved in artifacts/ directory"
echo "=========================================="
