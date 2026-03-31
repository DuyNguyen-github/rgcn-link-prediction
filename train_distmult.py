import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm, trange

from utils import load_data, negative_sampling, calc_mrr, sample_edge_uniform
from models import DistMult

def train_epoch(train_triplets, model, optimizer, batch_size, negative_sample, reg_ratio, num_entities, use_cuda, device):
    """
    Train for one epoch.
    
    Args:
        train_triplets: numpy array of shape (num_triplets, 3)
        model: DistMult model
        optimizer: Adam optimizer
        batch_size: number of positive samples per batch
        negative_sample: negative sample rate (how many negatives per positive)
        reg_ratio: regularization coefficient
        num_entities: total number of entities
        use_cuda: whether to use GPU
        device: torch device
    
    Returns:
        average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    n_batches = (len(train_triplets) + batch_size - 1) // batch_size
    
    # Sample edges uniformly
    all_edges = np.arange(len(train_triplets))
    np.random.shuffle(all_edges)
    
    for batch_idx in trange(n_batches, desc='Batches', position=1, leave=False):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(train_triplets))
        
        batch_edges = all_edges[start_idx:end_idx]
        pos_samples = train_triplets[batch_edges]
        
        # Generate negative samples
        samples, labels = negative_sampling(pos_samples, num_entities, negative_sample)
        
        # Convert to tensors
        samples = torch.from_numpy(samples).long()
        labels = torch.from_numpy(labels).float()
        
        if use_cuda:
            samples = samples.to(device)
            labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Compute loss
        loss = model.score_loss(samples, labels) + reg_ratio * model.reg_loss()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / n_batches

def evaluate(test_triplets, all_triplets, model, use_cuda, device):
    """
    Evaluate model on test set using filtered MRR metric.
    
    Args:
        test_triplets: numpy array of triplets to evaluate
        all_triplets: numpy array of all triplets (for filtering)
        model: DistMult model
        use_cuda: whether to use GPU
        device: torch device
    
    Returns:
        MRR score
    """
    model.eval()
    
    # Get embeddings
    with torch.no_grad():
        embedding = model.get_embedding()
        if use_cuda:
            embedding = embedding.to(device)
    
    # calc_mrr expects embedding and relation_embedding as separate parameters
    # We need to modify the call for DistMult (which has both in different places)
    test_triplets_tensor = torch.LongTensor(test_triplets)
    all_triplets_tensor = torch.LongTensor(all_triplets)
    
    if use_cuda:
        test_triplets_tensor = test_triplets_tensor.to(device)
        all_triplets_tensor = all_triplets_tensor.to(device)
    
    mrr = calc_mrr(embedding, model.relation_embedding, test_triplets_tensor, all_triplets_tensor, hits=[1, 3, 10])
    
    return mrr

def main(args):
    
    use_cuda = args.gpu >= 0 and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    best_mrr = 0
    
    # Load 30% sampled data
    print("\n=== Loading 30% Sampled wn18 Dataset ===")
    entity2id, relation2id, train_triplets, valid_triplets, test_triplets = load_data(args.data_dir)
    
    # Convert to all_triplets tensor for calc_mrr filtering
    all_triplets = torch.LongTensor(np.concatenate((train_triplets, valid_triplets, test_triplets)))
    
    # Convert test/valid to tensors
    valid_triplets_tensor = torch.LongTensor(valid_triplets)
    test_triplets_tensor = torch.LongTensor(test_triplets)
    
    if use_cuda:
        all_triplets = all_triplets.to(device)
        valid_triplets_tensor = valid_triplets_tensor.to(device)
        test_triplets_tensor = test_triplets_tensor.to(device)
    
    print(f"Number of entities: {len(entity2id)}")
    print(f"Number of relations: {len(relation2id)}")
    print(f"Number of training triplets: {len(train_triplets)}")
    print(f"Number of validation triplets: {len(valid_triplets)}")
    print(f"Number of test triplets: {len(test_triplets)}")
    
    # Create model
    print("\n=== Creating DistMult Model ===")
    model = DistMult(len(entity2id), len(relation2id), embedding_dim=args.embedding_dim)
    print(model)
    
    if use_cuda:
        model.cuda()
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print("\n=== Starting Training ===")
    for epoch in trange(1, args.n_epochs + 1, desc='Epochs', position=0):
        
        # Train
        avg_loss = train_epoch(
            train_triplets,
            model,
            optimizer,
            batch_size=args.batch_size,
            negative_sample=args.negative_sample,
            reg_ratio=args.regularization,
            num_entities=len(entity2id),
            use_cuda=use_cuda,
            device=device
        )
        
        # Evaluate
        if epoch % args.evaluate_every == 0:
            tqdm.write(f"\nEpoch {epoch}/{args.n_epochs} - Loss: {avg_loss:.6f}")
            
            if use_cuda:
                model.cpu()
            
            model.eval()
            valid_mrr = evaluate(valid_triplets, np.concatenate((train_triplets, valid_triplets, test_triplets)), 
                                model, use_cuda=False, device=torch.device('cpu'))
            
            if valid_mrr > best_mrr:
                best_mrr = valid_mrr
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch},
                          'best_distmult_model.pth')
                tqdm.write(f"New best MRR: {best_mrr:.6f}")
            
            if use_cuda:
                model.cuda()
    
    # Test evaluation
    print("\n=== Testing on Test Set ===")
    if use_cuda:
        model.cpu()
    
    model.eval()
    checkpoint = torch.load('best_distmult_model.pth')
    model.load_state_dict(checkpoint['state_dict'])
    
    test_mrr = evaluate(test_triplets, np.concatenate((train_triplets, valid_triplets, test_triplets)), 
                       model, use_cuda=False, device=torch.device('cpu'))
    
    print(f"\n=== Final Test Results ===")
    print(f"Best Validation MRR: {best_mrr:.6f}")
    print(f"Test MRR: {test_mrr:.6f}")

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='DistMult Baseline Model')
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, default='./data/wn18',
                       help='Path to dataset directory')
    
    # Model arguments
    parser.add_argument("--embedding-dim", type=int, default=100,
                       help='Entity and relation embedding dimension')
    
    # Training arguments
    parser.add_argument("--n-epochs", type=int, default=500,
                       help='Number of training epochs')
    parser.add_argument("--batch-size", type=int, default=128,
                       help='Batch size for training')
    parser.add_argument("--negative-sample", type=int, default=1,
                       help='Number of negative samples per positive sample')
    parser.add_argument("--lr", type=float, default=1e-2,
                       help='Learning rate for Adam optimizer')
    parser.add_argument("--regularization", type=float, default=1e-2,
                       help='L2 regularization coefficient')
    
    # Evaluation arguments
    parser.add_argument("--evaluate-every", type=int, default=50,
                       help='Evaluate on validation set every N epochs')
    
    # Device arguments
    parser.add_argument("--gpu", type=int, default=-1,
                       help='GPU device ID (use -1 for CPU)')
    
    args = parser.parse_args()
    print(args)
    
    main(args)
