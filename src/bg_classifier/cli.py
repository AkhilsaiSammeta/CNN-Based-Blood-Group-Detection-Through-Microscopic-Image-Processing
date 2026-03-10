from __future__ import annotations
import os
import argparse
import yaml
import pandas as pd
from typing import Any, Dict, Optional
from .data import scan_images_to_csv, load_dataset, split_dataset
from .model import ModelConfig, train_models, evaluate_models, save_models, load_models, predict


def load_config(path: Optional[str]) -> Dict[str, Any]:
    if path is None:
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def merge_cfg(defaults: Dict, overrides: Dict) -> Dict:
    out = defaults.copy()
    out.update(overrides or {})
    return out


def main():
    parser = argparse.ArgumentParser(description='Blood Group Classification CLI')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_scan = sub.add_parser('prepare-csv', help='Scan images and create a labeling CSV')
    p_scan.add_argument('--input-dir', required=True)
    p_scan.add_argument('--out-csv', default='dataset/labels.csv')

    p_autolabel = sub.add_parser('auto-label-wbc', help='Auto-label WBC dataset folders to dummy ABO/Rh labels (demo)')
    p_autolabel.add_argument('--images-root', required=True, help='Root folder containing class subfolders (e.g., EOSINOPHIL, LYMPHOCYTE, etc.)')
    p_autolabel.add_argument('--out-csv', default='dataset/labels.csv')

    p_train = sub.add_parser('train', help='Train ABO and Rh models')
    p_train.add_argument('--csv', required=True)
    p_train.add_argument('--out', default='artifacts')
    p_train.add_argument('--config', default=None)
    p_train.add_argument('--model-type', choices=['svm', 'rf', 'cnn', 'firefly_svm'], default='svm')

    p_eval = sub.add_parser('evaluate', help='Evaluate models on a split of the CSV')
    p_eval.add_argument('--csv', required=True)
    p_eval.add_argument('--models', default='artifacts')
    p_eval.add_argument('--config', default=None)

    p_pred = sub.add_parser('predict', help='Predict blood groups for images using saved models')
    p_pred.add_argument('--models', default='artifacts')
    p_pred.add_argument('--images', nargs='+', required=True)
    p_pred.add_argument('--config', default=None)

    args = parser.parse_args()

    if args.cmd == 'prepare-csv':
        path = scan_images_to_csv(args.input_dir, args.out_csv)
        print(f'Wrote CSV: {path}')
        return

    if args.cmd == 'auto-label-wbc':
        import glob
        import pandas as pd
        # Heuristic mapping from WBC class to ABO/Rh for demo purposes only
        class_to_labels = {
            'EOSINOPHIL': ('A', 'Positive'),
            'LYMPHOCYTE': ('B', 'Negative'),
            'MONOCYTE': ('AB', 'Positive'),
            'NEUTROPHIL': ('O', 'Negative'),
        }
        patterns = ['**/*.jpg', '**/*.jpeg', '**/*.png', '**/*.bmp']
        files = []
        for p in patterns:
            files.extend(glob.glob(os.path.join(args.images_root, p), recursive=True))
        rows = []
        for f in sorted(set(files)):
            cls = os.path.basename(os.path.dirname(f)).upper()
            if cls in class_to_labels:
                abo, rh = class_to_labels[cls]
                rows.append((f, abo, rh))
        if not rows:
            raise SystemExit('No images matched known WBC classes under the provided images root.')
        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        pd.DataFrame(rows, columns=['image_path', 'abo_label', 'rh_label']).to_csv(args.out_csv, index=False)
        print(f'Wrote auto-labeled CSV: {args.out_csv} with {len(rows)} rows')
        return

    # Common: config
    base_cfg = {
        'preprocess': {
            'target_size': [224, 224],
            'apply_clahe': True,
            'clahe_clip': 2.0,
            'clahe_grid': [8, 8],
        },
        'features': {
            'hsv_bins': [16, 16, 16],
            'lbp_radius': 2,
            'lbp_points': 16,
            'lbp_method': 'uniform',
        },
        'model': {
            'model_type': 'svm',
            'svm_c': 2.0,
            'svm_gamma': 'scale',
            'rf_estimators': 200,
            'rf_max_depth': None,
        }
    }
    user_cfg = load_config(getattr(args, 'config', None))
    cfg = merge_cfg(base_cfg, user_cfg)

    mc = ModelConfig(
        model_type=getattr(args, 'model_type', cfg['model']['model_type']) if hasattr(args, 'model_type') else cfg['model']['model_type'],
    )

    # Override nested dataclasses
    from .preprocess import PreprocessConfig
    from .features import FeatureConfig
    mc.preprocess = PreprocessConfig(
        target_size=tuple(cfg['preprocess']['target_size']),
        apply_clahe=cfg['preprocess']['apply_clahe'],
        clahe_clip=cfg['preprocess']['clahe_clip'],
        clahe_grid=tuple(cfg['preprocess']['clahe_grid']),
    )
    mc.features = FeatureConfig(
        hsv_bins=tuple(cfg['features']['hsv_bins']),
        lbp_radius=cfg['features']['lbp_radius'],
        lbp_points=cfg['features']['lbp_points'],
        lbp_method=cfg['features']['lbp_method'],
    )

    if args.cmd == 'train':
        df, abo, rh = load_dataset(args.csv)
        train_df, val_df, test_df = split_dataset(df)
        models = train_models(train_df['image_path'].tolist(), train_df['abo_label'].tolist(), train_df['rh_label'].tolist(), mc)
        os.makedirs(args.out, exist_ok=True)
        save_models(models, args.out)
        print(f'Models saved to: {args.out}')
        if not val_df.empty:
            metrics = evaluate_models(models, val_df['image_path'].tolist(), val_df['abo_label'].tolist(), val_df['rh_label'].tolist(), mc)
            print('Validation metrics:')
            print(metrics)
        return

    if args.cmd == 'evaluate':
        df, abo, rh = load_dataset(args.csv)
        _, val_df, test_df = split_dataset(df)
        models = load_models(args.models)
        eval_df = test_df if not test_df.empty else val_df
        metrics = evaluate_models(models, eval_df['image_path'].tolist(), eval_df['abo_label'].tolist(), eval_df['rh_label'].tolist(), mc)
        print('Evaluation metrics:')
        print(metrics)
        return

    if args.cmd == 'predict':
        models = load_models(args.models)
        abo, rh, abo_conf, rh_conf = predict(models, args.images, mc)
        out = pd.DataFrame({
            'image_path': args.images,
            'abo_pred': abo,
            'rh_pred': rh,
            'abo_confidence': abo_conf,
            'rh_confidence': rh_conf,
        })
        print(out.to_string(index=False))
        return


if __name__ == '__main__':
    main()
