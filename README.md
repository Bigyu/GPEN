# GPEN: Graph Neural Network with Tree-based Node Features

GPEN is a Graph Neural Network framework for subgraph classification tasks that leverages tree-based node features. When you run `main.py`, the system first constructs a spanning tree from the input graph using PageRank values as edge weights, then extracts tree-based features for improved subgraph representation learning.


## Parameters

### Dataset Parameters

- `--dataset` (str, default='em_user'): Dataset name to use for training
  - Available datasets: 'em_user', 'ppi_bp', 'hpo_metab', 'hpo_neuro', 'coreness', 'cut_ratio', 'density', 'component'

### Node Feature Parameters

- `--use_deg`: Use node degree as node features
- `--use_one`: Use homogeneous (all-ones) embeddings as node features  
- `--use_nodeid`: Use pretrained node embeddings from `./Emb` directory
- `--use_treeFeature`: Use tree-based positional features (DFS order)
- `--use_x_dis`: Use combined node ID and tree distance features

### Node Label Parameters

- `--use_maxzeroone`: Use max-zero-one labeling strategy for subgraphs
- `--use_emb`: Use pretrained embeddings with '_emb' suffix

### Training Parameters

- `--use_da`: Enable data augmentation using connected subgraphs
- `--minimum_spanning_tree`: Use minimum spanning tree instead of maximum spanning tree
- `--subtree` (int, default=5): Minimum subgraph size for data augmentation filtering
- `--repeat` (int, default=1): Number of repeated experiments for statistical significance
- `--device` (int, default=0): GPU device index (-1 for CPU)
- `--use_seed`: Use deterministic seeding for reproducible results

### Model Hyperparameters (loaded from config files)

- `hidden_dim` (int): Hidden dimension size for neural network layers
- `conv_layer` (int): Number of graph convolution layers
- `dropout` (float): Dropout rate for regularization
- `jk` (int): Whether to use Jumping Knowledge Network (1=True, 0=False)
- `pool` (str): Pooling method for subgraph embeddings ('mean', 'max', 'sum', 'size')
- `z_ratio` (float): Hyperparameter for TreeGCN convolution (range: 0.5-1.0)
- `aggr` (str): Aggregation method ('mean', 'sum', 'gcn')
- `lr` (float): Learning rate for optimization
- `batch_size` (int): Batch size for training
- `resi` (float): Learning rate reduction factor for ReduceLROnPlateau
- `aphla` (float): Alpha parameter for model
- `k` (float): K parameter for model

## Usage Examples

### Basic Usage

```bash
# Run with default parameters (em_user dataset, tree features)
python main.py --use_x_dis

# Run with node degree features
python main.py --dataset ppi_bp --use_deg
```

### Advanced Usage

```bash
# Use minimum spanning tree with data augmentation
python main.py --dataset em_user --use_x_dis --minimum_spanning_tree --use_da --subtree 10

# Enable deterministic training with multiple repeats
python main.py --dataset ppi_bp --use_treeFeature --use_seed --repeat 5

# Use specific GPU device
python main.py --dataset coreness --use_deg --device 1
```

### Feature Combination Examples

```bash
# Combine tree distance features with pretrained embeddings
python main.py --dataset em_user --use_x_dis --use_emb --repeat 5  --use_da --subtree 3
```

## Configuration Files

The system uses YAML configuration files in the `config/` directory to set hyperparameters for each dataset:

- `config/em_user.yml`: Parameters optimized for em_user dataset
- `config/ppi_bp.yml`: Parameters optimized for ppi_bp dataset
- `config/hpo_metab.yml`: Parameters optimized for hpo_metab dataset
- etc.


## Output
The system outputs:
- Training progress with loss and validation F1 scores
- Final test F1 score
- Average performance and standard error across multiple runs
- Training time statistics

## Prerequisites
- Python 3.7+
- PyTorch
- PyTorch Geometric
- NetworkX
- NumPy
- PyYAML