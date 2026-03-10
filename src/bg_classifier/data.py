from __future__ import annotations
import os
import glob
import pandas as pd
from typing import Tuple, List
from sklearn.model_selection import train_test_split

ABO_LABELS = ['A', 'B', 'AB', 'O']
RH_LABELS = ['Negative', 'Positive']


def scan_images_to_csv(input_dir: str, output_csv: str) -> str:
    """
    Scan a directory for images (jpg/png/jpeg) and create a CSV with columns:
    image_path, abo_label, rh_label (labels left empty for user to fill).
    Returns the CSV path.
    """
    patterns = ['**/*.jpg', '**/*.jpeg', '**/*.png', '**/*.bmp']
    files: List[str] = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(input_dir, p), recursive=True))
    files = sorted(set(files))
    df = pd.DataFrame({'image_path': files, 'abo_label': '', 'rh_label': ''})
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv


def load_dataset(csv_path: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(csv_path)
    if not {'image_path', 'abo_label', 'rh_label'}.issubset(df.columns):
        raise ValueError('CSV must contain columns: image_path, abo_label, rh_label')
    # Basic cleanup
    df['image_path'] = df['image_path'].astype(str)
    df['abo_label'] = df['abo_label'].astype(str).str.strip().str.upper()
    df['rh_label'] = df['rh_label'].astype(str).str.strip().str.capitalize()
    # Filter valid labels
    df = df[df['abo_label'].isin(ABO_LABELS) & df['rh_label'].isin(RH_LABELS)].copy()
    if df.empty:
        raise ValueError('No valid labeled rows found in CSV')
    return df, df['abo_label'], df['rh_label']


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42):
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state, shuffle=True, stratify=df[['abo_label', 'rh_label']])
    if val_size > 0:
        rel_val = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(train_df, test_size=rel_val, random_state=random_state, shuffle=True, stratify=train_df[['abo_label', 'rh_label']])
    else:
        val_df = pd.DataFrame(columns=df.columns)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
