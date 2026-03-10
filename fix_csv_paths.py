#!/usr/bin/env python3
"""
Convert Windows paths in CSV to relative paths for Ubuntu compatibility
"""
import pandas as pd
import os
from pathlib import Path

# Read the CSV
csv_path = "dataset/labels.csv"
df = pd.read_csv(csv_path)

print("Original sample paths:")
print(df['image_path'].head())
print()

# Function to convert Windows path to relative path
def fix_path(windows_path):
    """Convert Windows absolute path to relative path"""
    # Extract just the filename and parent folder structure
    # c:\Users\samme\Desktop\Project Major\cse-c\Files\dataset\images\TEST\EOSINOPHIL\_0_1616.jpeg
    # -> dataset/images/TEST/EOSINOPHIL/_0_1616.jpeg
    
    # Convert backslashes to forward slashes
    path_str = str(windows_path).replace('\\', '/')
    
    # Find 'dataset' in the path and keep from there onward
    if 'dataset' in path_str:
        idx = path_str.find('dataset')
        relative_path = path_str[idx:]
        return relative_path
    else:
        return windows_path

# Apply the fix
df['image_path'] = df['image_path'].apply(fix_path)

print("Fixed sample paths:")
print(df['image_path'].head())
print()

# Verify files exist
print("Checking if files exist...")
existing = 0
missing = 0
for path in df['image_path'].head(20):
    if os.path.exists(path):
        existing += 1
    else:
        missing += 1
        print(f"  ❌ Missing: {path}")

print(f"\n✓ Existing: {existing}/20")
if missing == 0:
    print("All paths look good!")
    
    # Save the fixed CSV
    df.to_csv(csv_path, index=False)
    print(f"\n✅ CSV updated: {csv_path}")
    print(f"Total rows fixed: {len(df)}")
else:
    print(f"\n⚠️  Some files are missing. Check directory structure.")
    print("\nExpected structure:")
    print("  dataset/")
    print("    images/")
    print("      TEST/")
    print("        EOSINOPHIL/")
    print("        LYMPHOCYTE/")
    print("        MONOCYTE/")
    print("        NEUTROPHIL/")
    print("      TRAIN/")
    print("        EOSINOPHIL/")
    print("        LYMPHOCYTE/")
    print("        MONOCYTE/")
    print("        NEUTROPHIL/")
    print("      TEST_SIMPLE/")
    print("        (similar structure)")
