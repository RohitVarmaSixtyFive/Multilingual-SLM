import os
import argparse
import random
from tqdm import tqdm

def split_data(file_path, train_ratio=0.8, val_ratio=0.1):
    """
    Splits a text file into training, validation, and test sets.

    Args:
        file_path (str): The path to the text file.
        train_ratio (float): The proportion of data to be used for training.
        val_ratio (float): The proportion of data to be used for validation.
    """
    base_dir = os.path.dirname(file_path)
    output_dir = os.path.join(base_dir, 'training_data')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Reading lines from {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Shuffle the lines
    print("Shuffling data...")
    random.shuffle(lines)

    # Calculate split indices
    total_lines = len(lines)
    train_end = int(total_lines * train_ratio)
    val_end = int(total_lines * (train_ratio + val_ratio))

    train_lines = lines[:train_end]
    val_lines = lines[train_end:val_end]
    test_lines = lines[val_end:]

    # Write to files
    with open(os.path.join(output_dir, 'train.txt'), 'w', encoding='utf-8') as f:
        for line in tqdm(train_lines, desc="Writing train set"):
            f.write(line)

    with open(os.path.join(output_dir, 'val.txt'), 'w', encoding='utf-8') as f:
        for line in tqdm(val_lines, desc="Writing val set"):
            f.write(line)

    with open(os.path.join(output_dir, 'test.txt'), 'w', encoding='utf-8') as f:
        for line in tqdm(test_lines, desc="Writing test set"):
            f.write(line)

    print(f"\nData from {file_path} split into train, val, and test sets.")
    print(f"Output written to {output_dir}")
    print(f"Train set: {len(train_lines)} lines")
    print(f"Validation set: {len(val_lines)} lines")
    print(f"Test set: {len(test_lines)} lines")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split a text file into train, test, and validation sets.")
    parser.add_argument("file_path", type=str, help="The path to the text file to split.")
    parser.add_argument("--train_ratio", type=float, default=0.95, help="The proportion of data for the training set. Default is 0.95.")
    parser.add_argument("--val_ratio", type=float, default=0.025, help="The proportion of data for the validation set. Default is 0.025.")
    
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if not (args.train_ratio > 0 and args.val_ratio > 0 and test_ratio > 0 and abs(args.train_ratio + args.val_ratio + test_ratio - 1.0) < 1e-9):
         raise ValueError("Ratios must be positive and sum to 1.")

    split_data(args.file_path, args.train_ratio, args.val_ratio)
