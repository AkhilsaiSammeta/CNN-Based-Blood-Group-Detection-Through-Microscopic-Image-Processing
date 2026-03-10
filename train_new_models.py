"""
Example script to train models with Firefly Optimization or CNN

Usage:
    # Train with Firefly-optimized SVM
    python train_new_models.py --model-type firefly_svm
    
    # Train with Convolutional Neural Network
    python train_new_models.py --model-type cnn
    
    # Train standard SVM (original)
    python train_new_models.py --model-type svm
"""
import os
import sys
import argparse

# Ensure project root is on sys.path
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.bg_classifier.data import load_dataset, split_dataset
from src.bg_classifier.model import ModelConfig, train_models, evaluate_models, save_models
from src.bg_classifier.preprocess import PreprocessConfig
from src.bg_classifier.features import FeatureConfig


def main():
    parser = argparse.ArgumentParser(description='Train Blood Group Classifier with advanced algorithms')
    parser.add_argument('--csv', default='dataset/labels.csv', help='Path to labels CSV')
    parser.add_argument('--out', default='artifacts', help='Output directory for models')
    parser.add_argument('--model-type', choices=['svm', 'rf', 'cnn', 'firefly_svm'], 
                       default='firefly_svm', help='Model type to train')
    
    # CNN specific parameters
    parser.add_argument('--cnn-filters', nargs='+', type=int, default=[32, 64, 128],
                       help='CNN convolution filter sizes per block')
    parser.add_argument('--cnn-dropout', type=float, default=0.3,
                       help='CNN dropout rate')
    parser.add_argument('--cnn-epochs', type=int, default=50,
                       help='CNN training epochs')
    parser.add_argument('--cnn-dense-units', type=int, default=128,
                       help='CNN dense layer units after convolution blocks')
    parser.add_argument('--cnn-batch-size', type=int, default=32,
                       help='CNN batch size for training/inference')
    parser.add_argument('--image-size', type=int, default=224,
                       help='Square input image size for preprocessing (e.g., 128 means 128x128)')
    parser.add_argument('--cnn-no-augmentation', action='store_true',
                       help='Disable CNN data augmentation')
    parser.add_argument('--cnn-no-class-weights', action='store_true',
                       help='Disable class-weighted CNN training')
    parser.add_argument('--cnn-backbone', choices=['custom', 'mobilenetv2'], default='custom',
                       help='CNN backbone architecture')
    parser.add_argument('--cnn-no-finetune', action='store_true',
                       help='Disable fine-tuning stage for transfer-learning backbones')
    parser.add_argument('--cnn-finetune-at', type=int, default=100,
                       help='Freeze layers before this index during MobileNetV2 fine-tuning')
    parser.add_argument('--cnn-finetune-lr', type=float, default=1e-5,
                       help='Learning rate for MobileNetV2 fine-tuning stage')
    
    # Firefly specific parameters
    parser.add_argument('--firefly-population', type=int, default=20,
                       help='Firefly population size')
    parser.add_argument('--firefly-generations', type=int, default=30,
                       help='Firefly generations')
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading dataset from {args.csv}...")
    df, abo_classes, rh_classes = load_dataset(args.csv)
    train_df, val_df, test_df = split_dataset(df)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"ABO classes: {abo_classes}")
    print(f"Rh classes: {rh_classes}")
    
    # Configure model
    mc = ModelConfig()
    mc.model_type = args.model_type
    mc.preprocess = PreprocessConfig(
        target_size=(args.image_size, args.image_size),
        apply_clahe=True,
        clahe_clip=2.0,
        clahe_grid=(8, 8)
    )
    mc.features = FeatureConfig(
        hsv_bins=(16, 16, 16),
        lbp_radius=2,
        lbp_points=16,
        lbp_method='uniform'
    )
    
    # Set model-specific parameters
    if args.model_type == 'cnn':
        mc.cnn_filters = args.cnn_filters
        mc.cnn_dropout = args.cnn_dropout
        mc.cnn_epochs = args.cnn_epochs
        mc.cnn_dense_units = args.cnn_dense_units
        mc.cnn_batch_size = args.cnn_batch_size
        mc.cnn_use_augmentation = not args.cnn_no_augmentation
        mc.cnn_use_class_weights = not args.cnn_no_class_weights
        mc.cnn_backbone = args.cnn_backbone
        mc.cnn_finetune = not args.cnn_no_finetune
        mc.cnn_finetune_at = args.cnn_finetune_at
        mc.cnn_finetune_lr = args.cnn_finetune_lr
        print(f"\nTraining CNN with filters: {mc.cnn_filters}")
        print(
            f"Dense units: {mc.cnn_dense_units}, Dropout: {mc.cnn_dropout}, "
            f"Epochs: {mc.cnn_epochs}, Batch size: {mc.cnn_batch_size}, "
            f"Image size: {args.image_size}x{args.image_size}, "
            f"Augmentation: {mc.cnn_use_augmentation}, "
            f"Class weights: {mc.cnn_use_class_weights}, "
            f"Backbone: {mc.cnn_backbone}, Finetune: {mc.cnn_finetune}"
        )
    elif args.model_type == 'firefly_svm':
        mc.firefly_population = args.firefly_population
        mc.firefly_generations = args.firefly_generations
        print(f"\nTraining SVM with Firefly Optimization")
        print(f"Population: {mc.firefly_population}, Generations: {mc.firefly_generations}")
    
    # Train models
    print(f"\nTraining {args.model_type.upper()} models...")
    models = train_models(
        train_df['image_path'].tolist(),
        train_df['abo_label'].tolist(),
        train_df['rh_label'].tolist(),
        mc
    )
    
    # Save models
    out_dir = os.path.join(args.out, args.model_type)
    os.makedirs(out_dir, exist_ok=True)
    save_models(models, out_dir)
    print(f"\nModels saved to: {out_dir}")
    
    # Evaluate on validation set
    if not val_df.empty:
        print("\nEvaluating on validation set...")
        metrics = evaluate_models(
            models,
            val_df['image_path'].tolist(),
            val_df['abo_label'].tolist(),
            val_df['rh_label'].tolist(),
            mc
        )
        print("\n=== Validation Metrics ===")
        print(f"ABO Accuracy: {metrics['abo']['accuracy']:.4f}")
        print(f"ABO F1 Score: {metrics['abo']['macro_f1']:.4f}")
        print(f"Rh Accuracy: {metrics['rh']['accuracy']:.4f}")
        print(f"Rh F1 Score: {metrics['rh']['macro_f1']:.4f}")
        
        # Print firefly results if available
        if 'firefly_params' in models:
            print("\n=== Firefly Optimization Results ===")
            print(f"ABO: C={models['firefly_params']['abo']['C']:.3f}, "
                  f"gamma={models['firefly_params']['abo']['gamma']:.3f}, "
                  f"fitness={models['firefly_params']['abo']['fitness']:.3f}")
            print(f"Rh: C={models['firefly_params']['rh']['C']:.3f}, "
                  f"gamma={models['firefly_params']['rh']['gamma']:.3f}, "
                  f"fitness={models['firefly_params']['rh']['fitness']:.3f}")
    
    # Evaluate on test set
    if not test_df.empty:
        print("\nEvaluating on test set...")
        test_metrics = evaluate_models(
            models,
            test_df['image_path'].tolist(),
            test_df['abo_label'].tolist(),
            test_df['rh_label'].tolist(),
            mc
        )
        print("\n=== Test Metrics ===")
        print(f"ABO Accuracy: {test_metrics['abo']['accuracy']:.4f}")
        print(f"ABO F1 Score: {test_metrics['abo']['macro_f1']:.4f}")
        print(f"Rh Accuracy: {test_metrics['rh']['accuracy']:.4f}")
        print(f"Rh F1 Score: {test_metrics['rh']['macro_f1']:.4f}")


if __name__ == '__main__':
    main()
