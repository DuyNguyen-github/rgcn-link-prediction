"""
Sample a percentage of triples from dataset files while maintaining format compatibility.

Usage:
    python sample_dataset.py --data-dir ./data/wn18 --sample-ratio 0.3 --seed 42
    
This script will create:
    - train_small.txt
    - valid_small.txt
    - test_small.txt
    
Original dict files (entities.dict, relations.dict) are reused as-is.
"""

import os
import argparse
import numpy as np
from collections import Counter


def load_triplets(file_path):
    """Load triplets from file as tuples of (head, relation, tail) strings."""
    triplets = []
    with open(file_path, 'r') as f:
        for line in f:
            head, relation, tail = line.strip().split('\t')
            triplets.append((head, relation, tail))
    return triplets


def save_triplets(file_path, triplets):
    """Save triplets to file in the original format."""
    with open(file_path, 'w') as f:
        for head, relation, tail in triplets:
            f.write(f"{head}\t{relation}\t{tail}\n")


def sample_triplets(triplets, sample_ratio, seed=42):
    """
    Randomly sample triplets maintaining reproducibility.
    
    Args:
        triplets: list of (head, relation, tail) tuples
        sample_ratio: fraction of triplets to sample (e.g., 0.1 for 10%)
        seed: random seed for reproducibility
        
    Returns:
        sampled triplets in the same order as input
    """
    np.random.seed(seed)
    
    n_samples = max(1, int(len(triplets) * sample_ratio))
    indices = np.random.choice(len(triplets), size=n_samples, replace=False)
    indices = np.sort(indices)  # maintain relative order for consistency
    
    sampled = [triplets[i] for i in indices]
    return sampled


def extract_entities_relations(triplets):
    """Extract unique entities and relations from triplets."""
    entities = set()
    relations = set()
    
    for head, relation, tail in triplets:
        entities.add(head)
        entities.add(tail)
        relations.add(relation)
    
    return entities, relations


def verify_sample_coverage(train, valid, test):
    """
    Verify that all entities and relations in valid/test are present in train.
    This is important for the KB completion task.
    """
    train_entities, train_relations = extract_entities_relations(train)
    
    for dataset_name, dataset in [('valid', valid), ('test', test)]:
        entities, relations = extract_entities_relations(dataset)
        
        missing_entities = entities - train_entities
        missing_relations = relations - train_relations
        
        if missing_entities or missing_relations:
            print(f"\n⚠️  WARNING: {dataset_name} set has entities/relations not in train set!")
            if missing_entities:
                print(f"   Missing entities: {len(missing_entities)} (e.g., {list(missing_entities)[:3]})")
            if missing_relations:
                print(f"   Missing relations: {len(missing_relations)} (e.g., {list(missing_relations)[:3]})")
            return False
    
    return True


def main(args):
    data_dir = args.data_dir
    sample_ratio = args.sample_ratio
    seed = args.seed
    
    print(f"Sampling dataset from {data_dir}")
    print(f"Sample ratio: {sample_ratio * 100}%")
    print(f"Random seed: {seed}\n")
    
    # Load original triplets
    train_path = os.path.join(data_dir, 'train.txt')
    valid_path = os.path.join(data_dir, 'valid.txt')
    test_path = os.path.join(data_dir, 'test.txt')
    
    print("Loading original data...")
    train_triplets = load_triplets(train_path)
    valid_triplets = load_triplets(valid_path)
    test_triplets = load_triplets(test_path)
    
    print(f"  Original train: {len(train_triplets)} triplets")
    print(f"  Original valid: {len(valid_triplets)} triplets")
    print(f"  Original test:  {len(test_triplets)} triplets")
    print(f"  Total:          {len(train_triplets) + len(valid_triplets) + len(test_triplets)} triplets\n")
    
    # Sample triplets
    print("Sampling triplets...")
    sampled_train = sample_triplets(train_triplets, sample_ratio, seed)
    sampled_valid = sample_triplets(valid_triplets, sample_ratio, seed)
    sampled_test = sample_triplets(test_triplets, sample_ratio, seed)
    
    print(f"  Sampled train: {len(sampled_train)} triplets")
    print(f"  Sampled valid: {len(sampled_valid)} triplets")
    print(f"  Sampled test:  {len(sampled_test)} triplets")
    print(f"  Total:         {len(sampled_train) + len(sampled_valid) + len(sampled_test)} triplets\n")
    
    # Verify coverage
    print("Verifying dataset coverage...")
    coverage_ok = verify_sample_coverage(sampled_train, sampled_valid, sampled_test)
    if coverage_ok:
        print("✓ All valid/test entities and relations are present in train set\n")
    
    # Save sampled triplets
    print("Saving sampled triplets...")
    train_small_path = os.path.join(data_dir, 'train_small.txt')
    valid_small_path = os.path.join(data_dir, 'valid_small.txt')
    test_small_path = os.path.join(data_dir, 'test_small.txt')
    
    save_triplets(train_small_path, sampled_train)
    save_triplets(valid_small_path, sampled_valid)
    save_triplets(test_small_path, sampled_test)
    
    print(f"  Saved: {train_small_path}")
    print(f"  Saved: {valid_small_path}")
    print(f"  Saved: {test_small_path}\n")
    
    # Extract metadata
    entities, relations = extract_entities_relations(
        sampled_train + sampled_valid + sampled_test
    )
    
    print("Dataset Statistics:")
    print(f"  Unique entities:  {len(entities)}")
    print(f"  Unique relations: {len(relations)}")
    print(f"  Avg triples per entity: {(len(sampled_train) + len(sampled_valid) + len(sampled_test)) / len(entities):.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sample triplets from KB dataset')
    parser.add_argument('--data-dir', type=str, default='./data/wn18',
                        help='Path to dataset directory (e.g., ./data/wn18)')
    parser.add_argument('--sample-ratio', type=float, default=0.1,
                        help='Fraction of triplets to sample (default: 0.1 for 10%)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    main(args)
