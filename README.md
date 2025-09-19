# Outlier Detection using Variational Autoencoders (VAE)

## Assignment 3 - Identifying Outliers in Data using Variational Autoencoders

### Team Members
- Priyanshi Peswani (CS24MTECH14007)
- Anya Gupta (CS24MTECH11020)  
- Kshitij Shrivastava (SM24MTECH14005)

## Overview

This project implements an unsupervised outlier detection system using **Variational Autoencoders (VAE)** combined with **K-means clustering**. The approach learns a compact latent representation of the data and identifies outliers based on clustering characteristics in the latent space.

## Dataset

- **Source**: Downloaded from Google Drive using `gdown` library
- **Format**: CSV file with numerical features
- **Dimensions**: 10 features per sample
- **Preprocessing**: StandardScaler normalization applied

## Implementation Details

### 1. Data Exploration and Preprocessing

The implementation includes comprehensive exploratory data analysis:

```python
# Data loading from Google Drive
file_id = "19peNFY_6mfv9efCkYyVoCd9RBXUFzjHs"
gdown.download(f"https://drive.google.com/uc?id={file_id}", "downloaded_file.ext")

# Preprocessing pipeline
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
```

**Visualization Techniques Used:**
- Histograms for feature distributions
- Correlation heatmaps
- Pairplot analysis with KDE
- PCA scree plots and 2D scatter plots
- t-SNE visualization
- Distance distribution analysis

### 2. Variational Autoencoder Architecture

**Functional Implementation** (not class-based):

```python
# Encoder: Input → Hidden → Latent Parameters
def encoder(x, fc1, fc_mu, fc_logvar):
    h = F.relu(fc1(x))
    mu = fc_mu(h)
    logvar = fc_logvar(h)
    return mu, logvar

# Decoder: Latent → Hidden → Reconstruction  
def decoder(z, fc2, fc3):
    h = F.relu(fc2(z))
    return torch.sigmoid(fc3(h))
```

**Network Architecture:**
- **Input Layer**: 10 dimensions
- **Hidden Layer**: 128 neurons with ReLU activation
- **Latent Space**: 2 dimensions (μ and log σ²)
- **Output Layer**: 10 dimensions with Sigmoid activation

**Hyperparameters:**
```python
input_dim = 10
hidden_dim = 128  
latent_dim = 2
learning_rate = 0.001
epochs = 1000
batch_size = 32
```

### 3. Loss Function

```python
def loss_function(recon_x, x, mu, logvar):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + 0.01 * kl_div
```

- **Reconstruction Loss**: MSE between input and reconstructed output
- **KL Divergence**: Regularization term (β = 0.01)
- **Weight Initialization**: Xavier uniform initialization

### 4. Custom K-means Implementation

**From-scratch implementation** using PyTorch tensors:

```python
def kmeans(data, k, max_iters=100):
    # Random centroid initialization
    random_indices = torch.randint(0, data.shape[0], (k,))
    centroids = data[random_indices]
    
    for iteration in range(max_iters):
        # Distance computation and cluster assignment
        distances = torch.cdist(data, centroids, p=2)
        cluster_assignments = torch.argmin(distances, dim=1)
        
        # Convergence check
        if torch.all(cluster_assignments == prev_assignments):
            break
            
        # Centroid update
        new_centroids = torch.stack([
            data[cluster_assignments == i].mean(dim=0) for i in range(k)
        ])
        centroids = new_centroids
        
    return cluster_assignments, centroids
```

**Clustering Parameters:**
- **Number of clusters (k)**: 20
- **Applied to**: 2D latent space representations
- **Distance metric**: Euclidean distance

### 5. Outlier Detection Criteria

Two complementary approaches for outlier identification:

```python
def find_outliers_updated(data, cluster_assignments, centroids):
    # Small cluster detection
    cluster_sizes = np.bincount(cluster_assignments)
    small_clusters = np.where(cluster_sizes < 3)[0]
    
    # Boundary outlier detection  
    distances = np.linalg.norm(data - centroids[cluster_assignments], axis=1)
    threshold = np.percentile(distances, 97)
    boundary_outliers = np.where(distances > threshold)[0]
    
    return small_clusters.tolist(), boundary_outliers.tolist()
```

**Criteria:**
1. **Small Clusters**: Clusters containing fewer than 3 data points
2. **Boundary Outliers**: Points beyond 97th percentile distance from cluster centroids

### 6. Visualization System

Comprehensive plotting function with:
- Color-coded clusters (20 distinct colors using tab20 colormap)
- Centroid markers (black X symbols)
- Highlighted outliers (red for boundary, magenta for small clusters)  
- Jitter applied to reduce overplotting
- Configurable plot aesthetics and zoom levels

## Results and Analysis

### Training Process
- **Loss Monitoring**: Printed every 100 epochs
- **Optimization**: Adam optimizer
- **Convergence**: Model trains for 1000 epochs

### Outlier Detection Output
- **Cluster Analysis**: Size distribution across 20 clusters
- **Small Cluster Identification**: Clusters flagged with < 3 points
- **Boundary Outlier Count**: Points exceeding distance threshold
- **Per-cluster Statistics**: Breakdown of outlier types per cluster

### Visualization Results
- **2D Latent Space Plot**: Shows clustering structure
- **Outlier Highlighting**: Visual identification of anomalies
- **Centroid Visualization**: Cluster center locations

## Usage Instructions

### Setup and Installation
```bash
pip install pandas scikit-learn torch matplotlib seaborn gdown numpy
```

### Execution Steps
1. **Data Loading**: Download dataset from Google Drive
2. **Preprocessing**: Apply scaling and exploratory analysis
3. **VAE Training**: Train autoencoder for 1000 epochs
4. **Latent Encoding**: Extract 2D representations
5. **Clustering**: Apply K-means with k=20
6. **Outlier Detection**: Identify anomalies using dual criteria
7. **Visualization**: Generate plots and analysis

### Key Functions
- `encoder()`, `decoder()`, `vae_forward()`: VAE components
- `kmeans()`: Custom clustering implementation  
- `find_outliers_updated()`: Outlier identification
- `plot_clusters_with_outliers()`: Visualization
- `count_outliers_per_cluster()`: Statistical analysis

## Technical Specifications

### Reproducibility
```python
seed = 61625
random.seed(seed)
np.random.seed(seed) 
torch.manual_seed(seed)
```

### Implementation Notes
- **Functional Style**: Functions rather than classes
- **Manual Parameter Management**: Explicit layer handling
- **Custom Implementations**: K-means built from scratch
- **Batch Processing**: DataLoader with shuffling
- **No GPU Acceleration**: CPU-based computation

## File Structure
```
├── Fraud_assignment3.ipynb    # Complete implementation
├── downloaded_file.ext        # Dataset file
└── README.md                  # This documentation
```

## Limitations and Considerations

1. **Latent Dimension**: Fixed at 2 for visualization (may limit representation capacity)
2. **Threshold Selection**: 97th percentile chosen empirically
3. **Cluster Count**: k=20 set without optimization
4. **Architecture**: Simple feedforward networks
5. **Evaluation**: No ground truth comparison metrics

## Academic Context

This implementation demonstrates:
- Unsupervised anomaly detection techniques
- Variational autoencoder theory and practice
- Custom algorithm implementation
- Data visualization and analysis methods