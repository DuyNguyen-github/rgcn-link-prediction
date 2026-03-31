# R-GCN Link Prediction

PyTorch implementation of Relational Graph Convolutional Networks (R-GCN) for link prediction in knowledge graphs.

## Overview

This project implements R-GCN with a scoring function for link prediction tasks on knowledge graph datasets. The model learns to predict missing relations between entities by leveraging relational graph structure.

## Features

- **R-GCN Encoder**: Relational graph convolution layer implementation
- **Link Prediction Scoring**: DistMult-based scoring function for triple classification
- **Large-scale Datasets**: Support for FB15k-237 and WN18 knowledge graphs
- **Efficient Training**: Uses graph sampling and negative sampling strategies
- **Evaluation Metrics**: MRR (Mean Reciprocal Rank) and Hits@K metrics

## Installation

### Requirements
- Python 3.7+
- PyTorch 1.7+
- torch_geometric 1.7+

Install dependencies:
```bash
pip install torch==1.7.1
pip install torch-geometric==1.7.0 torch-scatter==2.0.6 torch-sparse==0.6.9
```

## Usage

### Prepare Data

Data should be organized with entities and relations dictionaries:
```
data/
├── FB15k-237/
│   ├── train.txt
│   ├── valid.txt
│   ├── test.txt
│   ├── entities.dict
│   └── relations.dict
└── wn18/
    ├── train.txt
    ├── valid.txt
    ├── test.txt
    ├── entities.dict
    └── relations.dict
```

### Train Model

```bash
python main.py --dataset wn18 --gpu 0
python main.py --dataset FB15k-237 --gpu 0
```

### Training Options

```bash
python main.py --help
# Key arguments:
# --dataset: wn18 or FB15k-237
# --gpu: GPU device ID (-1 for CPU)
# --batch-size: Training batch size
# --kernel-size: R-GCN kernel size
# --padding: Input padding
```

### Quick Testing

For smaller datasets:
```bash
python sample_dataset.py
python create_subset.py
```

## Project Structure

```
├── main.py              # Main training script
├── models.py            # R-GCN model architecture
├── utils.py             # Data loading and utilities
├── train_distmult.py    # DistMult baseline training
├── data/                # Knowledge graph datasets
│   ├── FB15k-237/
│   └── wn18/
└── requirements.txt
```

## Datasets

### WN18 (WordNet)
- WordNet knowledge graph for link prediction
- ~41K entities, ~18 relations
- 141K training triples

### FB15k-237 (Freebase)
- Freebase knowledge subgraph
- ~14.5K entities, ~237 relations
- 310K training triples

## Evaluation Metrics

- **MRR** (Mean Reciprocal Rank): Average inverse rank of correct prediction
- **Hits@1/3/10**: Percentage of correct predictions in top K ranks

## References

- [Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103)
- [DistMult: Embedding Entities and Relations](https://arxiv.org/abs/1412.6575)

## License

See LICENSE file for details.