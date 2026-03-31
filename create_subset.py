# create_subset.py
import random

def sample_file(input_path, output_path, ratio=0.3):
    with open(input_path, 'r') as f:
        lines = f.readlines()

    sample_size = int(len(lines) * ratio)
    sampled = random.sample(lines, sample_size)

    with open(output_path, 'w') as f:
        f.writelines(sampled)

# apply cho 3 file
sample_file('data/FB15k-237/train.txt', 'data/FB15k-237-sub/train.txt')
sample_file('data/FB15k-237/valid.txt', 'data/FB15k-237-sub/valid.txt')
sample_file('data/FB15k-237/test.txt', 'data/FB15k-237-sub/test.txt')