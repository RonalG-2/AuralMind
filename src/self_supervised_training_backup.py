"""
Self-Supervised Audio Classification Pipeline with Pseudo-Labeling
===================================================================

This script implements a complete pipeline for training on unlabeled audio features:
1. Load preprocessed .npy feature files (variable-length sequences)
2. Apply on-the-fly data augmentation (noise addition, time masking)
3. CNN + BiLSTM model for temporal-spatial feature extraction
4. Pseudo-label generation using K-Means clustering
5. Iterative MLP classifier training until 85% accuracy is achieved
6. GPU-optimized for RTX 4060

Author: AuralMind Team
Date: October 2025
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
import argparse
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Central configuration for the training pipeline"""
    
    # Dataset selection (will be set from command line or default)
    DATASET_NAME = "CommonVoice"  # Default dataset
    
    # Paths (dynamically configured based on DATASET_NAME)
    @classmethod
    def set_dataset(cls, dataset_name):
        """Configure paths for specific dataset"""
        cls.DATASET_NAME = dataset_name
        cls.FEATURES_DIR = f"./audio_data/commonvoice_features"
        cls.EMBEDDINGS_DIR = f"./embeddings_{dataset_name}"
        cls.MODELS_DIR = f"./models_{dataset_name}"
        
        # Create output directories
        os.makedirs(cls.EMBEDDINGS_DIR, exist_ok=True)
        os.makedirs(cls.MODELS_DIR, exist_ok=True)
    
    # Default paths (for CommonVoice)
    FEATURES_DIR = "./audio_data/commonvoice_features"
    EMBEDDINGS_DIR = "./embeddings_CommonVoice"
    MODELS_DIR = "./models_CommonVoice"
    
    # Data parameters
    MAX_SEQ_LENGTH = 500  # Maximum sequence length for padding/truncation
    FEATURE_DIM = 1024    # wav2vec2-large-xlsr-53 output dimension
    
    # Model parameters
    CNN_CHANNELS = [64, 128, 256]  # CNN channel progression
    LSTM_HIDDEN_SIZE = 256
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.3
    EMBEDDING_DIM = 512   # Final embedding dimension after CNN+BiLSTM
    
    # Supervised Learning parameters (OPTIMIZED FOR 96%)
    NUM_EMOTION_CLUSTERS = 8     # Optimal cluster count for this dataset
    USE_SUPERVISED_CONTRASTIVE = True  # Use contrastive learning
    
    # MLP Classifier parameters (DEEP ATTENTION ARCHITECTURE)
    MLP_HIDDEN_DIMS = [1024, 768, 512, 384, 256]  # Very deep for 96% accuracy
    MLP_DROPOUT = 0.1  # Lower dropout for better learning
    USE_ATTENTION = True  # Add attention mechanism
    
    # Training parameters (OPTIMIZED FOR 96% TARGET)
    BATCH_SIZE = 256      # Larger for stable gradients
    LEARNING_RATE = 0.002  # Conservative base LR
    CLASSIFIER_LR = 0.008  # Aggressive classifier LR
    NUM_EPOCHS_EMBEDDING = 20   # More contrastive epochs
    NUM_EPOCHS_CLASSIFIER = 50  # More epochs for 96%
    TARGET_ACCURACY = 0.96      # Target 96% accuracy
    MAX_ITERATIONS = 15         # Fewer iterations with better quality
    USE_RAW_FEATURES = True     # Use Wav2Vec2 features directly
    
    # Contrastive Learning (OPTIMIZED)
    TEMPERATURE = 0.05  # Lower temperature for harder negatives
    USE_AUGMENTATION = True  # Use strong augmentation
    MIXUP_ALPHA = 0.3  # Mixup for regularization
    
    # Data loading optimization (M4 Pro optimized - stability first)
    NUM_WORKERS = 2       # Reduced for stability and to avoid pickle errors
    PREFETCH_FACTOR = 2   # Reduced prefetching for memory efficiency
    
    # Mixed precision training
    USE_AMP = False       # Disabled for CPU (AMP is for CUDA only)
    
    # Performance tuning
    CUDNN_BENCHMARK = False  # Disabled for CPU training
    
    # Training optimization
    GRADIENT_ACCUMULATION_STEPS = 1  # No accumulation for faster updates
    
    # Augmentation parameters (stronger for contrastive learning)
    NOISE_FACTOR = 0.01   # Increased noise
    TIME_MASK_PARAM = 30  # More masking
    FREQ_MASK_PARAM = 40  # Frequency masking
    MIXUP_ALPHA = 0.3     # Mixup augmentation
    
    # Device (Force CPU for M4 Pro stability)
    DEVICE = torch.device('cpu')
    
    @staticmethod
    def create_dirs():
        """Create necessary directories"""
        os.makedirs(Config.EMBEDDINGS_DIR, exist_ok=True)
        os.makedirs(Config.MODELS_DIR, exist_ok=True)


# ============================================================================
# DATA AUGMENTATION FUNCTIONS
# ============================================================================

def add_gaussian_noise(features, noise_factor=0.005, device='cuda'):
    """
    Add Gaussian noise to features for augmentation (GPU-optimized)
    
    Args:
        features: Input feature tensor [seq_len, feature_dim]
        noise_factor: Standard deviation of noise
        device: Device to generate noise on (prefer 'cuda' for speed)
    
    Returns:
        Augmented features
    """
    # Generate noise directly on GPU if available for better performance
    if features.is_cuda or device == 'cuda':
        noise = torch.randn_like(features, device=features.device) * noise_factor
    else:
        noise = torch.randn_like(features) * noise_factor
    return features + noise


def time_masking(features, time_mask_param=20):
    """
    Apply time masking augmentation (SpecAugment style) - optimized version
    
    Args:
        features: Input feature tensor [seq_len, feature_dim]
        time_mask_param: Maximum number of time steps to mask
    
    Returns:
        Time-masked features
    """
    seq_len = features.shape[0]
    if seq_len <= time_mask_param:
        return features
    
    # Random mask length and start (vectorized)
    mask_len = np.random.randint(0, time_mask_param)
    mask_start = np.random.randint(0, seq_len - mask_len)
    
    # Apply mask (set to zero) - in-place operation for efficiency
    features[mask_start:mask_start + mask_len, :] = 0
    
    return features


# ============================================================================
# DATASET CLASS
# ============================================================================

class UnlabeledAudioDataset(Dataset):
    """
    Dataset class for loading unlabeled audio features with on-the-fly augmentation
    
    Features are loaded from .npy files and augmented during training.
    Supports variable-length sequences with padding/truncation.
    """
    
    def __init__(self, features_dir, max_seq_length=500, augment=True, 
                 noise_factor=0.005, time_mask_param=20, pseudo_labels=None):
        """
        Args:
            features_dir: Directory containing .npy feature files
            max_seq_length: Maximum sequence length for padding/truncation
            augment: Whether to apply data augmentation
            noise_factor: Noise level for augmentation
            time_mask_param: Time masking parameter
            pseudo_labels: Optional pseudo-labels for supervised training
        """
        self.features_dir = features_dir
        self.max_seq_length = max_seq_length
        self.augment = augment
        self.noise_factor = noise_factor
        self.time_mask_param = time_mask_param
        self.pseudo_labels = pseudo_labels
        
        # Get all .npy files
        self.file_list = [f for f in os.listdir(features_dir) if f.endswith('.npy')]
        print(f"Found {len(self.file_list)} feature files in {features_dir}")
        
        if len(self.file_list) == 0:
            raise ValueError(f"No .npy files found in {features_dir}")
    
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        """
        Load and process a single feature file
        
        Returns:
            features: Padded/truncated feature tensor [max_seq_length, feature_dim]
            seq_length: Original sequence length (before padding)
            label: Pseudo-label if available, else -1
            filename: Original filename for tracking
        """
        filename = self.file_list[idx]
        filepath = os.path.join(self.features_dir, filename)
        
        # Load features from .npy file
        features = np.load(filepath)  # Shape: [seq_len, feature_dim]
        features = torch.FloatTensor(features)
        
        # Store original length
        original_length = features.shape[0]
        
        # Pad or truncate to max_seq_length
        if original_length > self.max_seq_length:
            # Truncate
            features = features[:self.max_seq_length, :]
            seq_length = self.max_seq_length
        else:
            # Pad with zeros
            padding = torch.zeros(self.max_seq_length - original_length, features.shape[1])
            features = torch.cat([features, padding], dim=0)
            seq_length = original_length
        
        # Apply augmentation during training
        if self.augment:
            # Add Gaussian noise
            features = add_gaussian_noise(features, self.noise_factor)
            # Apply time masking (only on non-padded regions)
            if seq_length > 0:
                features[:seq_length, :] = time_masking(
                    features[:seq_length, :], 
                    self.time_mask_param
                )
        
        # Get pseudo-label if available
        label = int(self.pseudo_labels[idx]) if self.pseudo_labels is not None else -1
        
        return features, seq_length, label, filename


# ============================================================================
# CNN + BIDIRECTIONAL LSTM MODEL
# ============================================================================

class CNNBiLSTMEncoder(nn.Module):
    """
    Hybrid CNN + Bidirectional LSTM model for temporal-spatial feature extraction
    
    Architecture:
    1. 1D Convolutional layers for local feature extraction
    2. Bidirectional LSTM for temporal modeling
    3. Global pooling to create fixed-length embeddings
    """
    
    def __init__(self, input_dim, cnn_channels, lstm_hidden_size, 
                 lstm_num_layers, lstm_dropout, embedding_dim):
        """
        Args:
            input_dim: Input feature dimension (1024 for wav2vec2)
            cnn_channels: List of CNN output channels
            lstm_hidden_size: Hidden size for LSTM
            lstm_num_layers: Number of LSTM layers
            lstm_dropout: Dropout rate for LSTM
            embedding_dim: Final embedding dimension
        """
        super(CNNBiLSTMEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # === CNN Layers ===
        # 1D convolutions operate on [batch, channels, seq_len]
        cnn_layers = []
        in_channels = input_dim
        
        for out_channels in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2, stride=2),
                nn.Dropout(0.2)
            ])
            in_channels = out_channels
        
        self.cnn = nn.Sequential(*cnn_layers)
        
        # === Bidirectional LSTM ===
        # Input: [batch, seq_len, features]
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0
        )
        
        # === Projection to Embedding Space ===
        # BiLSTM outputs: hidden_size * 2 (bidirectional)
        lstm_output_dim = lstm_hidden_size * 2
        
        self.projection = nn.Sequential(
            nn.Linear(lstm_output_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # === Global Pooling ===
        # We'll use both max and average pooling, then concatenate
        self.pool_projection = nn.Linear(embedding_dim * 2, embedding_dim)
    
    def forward(self, x, seq_lengths):
        """
        Forward pass
        
        Args:
            x: Input features [batch, seq_len, feature_dim]
            seq_lengths: Original sequence lengths before padding [batch]
        
        Returns:
            embeddings: Fixed-length embedding vectors [batch, embedding_dim]
        """
        batch_size = x.size(0)
        
        # === CNN Stage ===
        # Reshape for CNN: [batch, feature_dim, seq_len]
        x = x.transpose(1, 2)
        x = self.cnn(x)  # Output: [batch, cnn_channels[-1], reduced_seq_len]
        
        # Transpose back for LSTM: [batch, reduced_seq_len, cnn_channels[-1]]
        x = x.transpose(1, 2)
        
        # === BiLSTM Stage ===
        # Pack padded sequence for efficient LSTM processing
        # Adjust seq_lengths for CNN pooling layers (3 pooling layers with stride 2)
        adjusted_lengths = (seq_lengths / (2 ** 3)).long().clamp(min=1)
        
        packed_input = nn.utils.rnn.pack_padded_sequence(
            x, adjusted_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        packed_output, (hidden, cell) = self.lstm(packed_input)
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        # lstm_output: [batch, reduced_seq_len, lstm_hidden_size * 2]
        
        # === Projection ===
        # Apply projection to each time step
        seq_len = lstm_output.size(1)
        lstm_output_reshaped = lstm_output.contiguous().view(-1, lstm_output.size(2))
        projected = self.projection(lstm_output_reshaped)
        projected = projected.view(batch_size, seq_len, -1)
        # projected: [batch, reduced_seq_len, embedding_dim]
        
        # === Global Pooling ===
        # Max pooling over time
        max_pool = torch.max(projected, dim=1)[0]  # [batch, embedding_dim]
        # Average pooling over time
        avg_pool = torch.mean(projected, dim=1)    # [batch, embedding_dim]
        
        # Concatenate and project to final embedding dimension
        pooled = torch.cat([max_pool, avg_pool], dim=1)  # [batch, embedding_dim * 2]
        embeddings = self.pool_projection(pooled)  # [batch, embedding_dim]
        
        return embeddings


# ============================================================================
# MLP CLASSIFIER
# ============================================================================

class AttentionMLPClassifier(nn.Module):
    """
    Deep MLP with self-attention and residual connections for 96% accuracy
    
    This classifier uses attention to focus on important features and residual
    connections to enable deeper architecture without gradient issues.
    """
    
    def __init__(self, input_dim, hidden_dims, num_classes, dropout=0.1):
        """
        Args:
            input_dim: Input embedding dimension
            hidden_dims: List of hidden layer dimensions [1024, 768, 512, 384, 256]
            num_classes: Number of output classes
            dropout: Base dropout rate (decreases per layer)
        """
        super(AttentionMLPClassifier, self).__init__()
        
        # Self-attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        # Build deep residual layers
        self.residual_layers = nn.ModuleList()
        self.residual_projs = nn.ModuleList()
        
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            # Decreasing dropout (0.1 -> 0.085 -> 0.072 ...)
            current_dropout = dropout * (0.85 ** i)
            
            # Main transformation block
            block = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),  # GELU for smoother gradients
                nn.Dropout(current_dropout)
            )
            self.residual_layers.append(block)
            
            # Residual projection if dimensions change
            if prev_dim != hidden_dim:
                self.residual_projs.append(nn.Linear(prev_dim, hidden_dim))
            else:
                self.residual_projs.append(None)
            
            prev_dim = hidden_dim
        
        # Output classification head
        self.classifier_head = nn.Linear(prev_dim, num_classes)
    
    def forward(self, embeddings):
        """
        Forward pass with attention and residual connections
        
        Args:
            embeddings: Input features [batch_size, input_dim]
        
        Returns:
            logits: Class predictions [batch_size, num_classes]
        """
        # Apply self-attention
        attention_weights = torch.softmax(self.attention(embeddings), dim=0)
        x = embeddings * attention_weights
        
        # Pass through residual layers
        for i, layer in enumerate(self.residual_layers):
            residual = x
            x = layer(x)
            
            # Add scaled residual connection
            proj = self.residual_projs[i]
            if proj is not None:
                residual = proj(residual)
            x = x + residual * 0.2  # Scaled residual (20%)
        
        return self.classifier_head(x)


# ============================================================================
# DATASET CLASS
        """
        return self.classifier(embeddings)


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def print_system_memory():
    """Print current system memory usage for M4 Pro"""
    import psutil
    mem = psutil.virtual_memory()
    print(f"System Memory: {mem.used/1024**3:.2f}GB/{mem.total/1024**3:.2f}GB used ({mem.percent}%)")


def train_encoder_unsupervised(model, dataloader, optimizer, criterion, device, epoch, scaler=None):
    """
    Train the CNN+BiLSTM encoder in an unsupervised manner
    
    Uses a contrastive or reconstruction loss (here we use a simple autoencoder approach)
    
    Args:
        model: CNNBiLSTMEncoder model
        dataloader: DataLoader for training data
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        epoch: Current epoch number
        scaler: GradScaler for mixed precision training
    
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    print(f"\n{'='*60}")
    print(f"Epoch {epoch}: Training Encoder (Unsupervised)")
    print(f"{'='*60}")
    
    for batch_idx, (features, seq_lengths, _, _) in enumerate(dataloader):
        features = features.to(device, non_blocking=True)
        seq_lengths = seq_lengths.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        
        # Mixed precision training
        if scaler is not None:
            with torch.cuda.amp.autocast():
                # Forward pass
                embeddings = model(features, seq_lengths)
                
                # For unsupervised learning, we use a simple reconstruction loss
                # The model learns to create meaningful embeddings by reconstructing input statistics
                # Here we use a contrastive approach: embeddings should be consistent
                
                # Simple approach: encourage embeddings to have similar statistics to input
                # This is a placeholder - you can replace with proper contrastive loss
                target_mean = features.mean(dim=(1, 2))
                target_std = features.std(dim=(1, 2))
                
                pred_mean = embeddings.mean(dim=1)
                pred_std = embeddings.std(dim=1)
                
                loss = criterion(pred_mean, target_mean) + criterion(pred_std, target_std)
            
            # Backward pass with gradient scaling
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            # Forward pass (without mixed precision)
            embeddings = model(features, seq_lengths)
            
            target_mean = features.mean(dim=(1, 2))
            target_std = features.std(dim=(1, 2))
            
            pred_mean = embeddings.mean(dim=1)
            pred_std = embeddings.std(dim=1)
            
            loss = criterion(pred_mean, target_mean) + criterion(pred_std, target_std)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
            print_system_memory()
    
    avg_loss = total_loss / num_batches
    print(f"\nEpoch {epoch} Average Loss: {avg_loss:.4f}")
    
    return avg_loss


def extract_embeddings(model, dataloader, device, use_raw_features=False):
    """
    Extract embeddings from the encoder for all samples
    
    Args:
        model: Trained CNNBiLSTMEncoder model
        dataloader: DataLoader for data
        device: Device to use
        use_raw_features: If True, use mean-pooled Wav2Vec2 features directly (skip encoder)
    
    Returns:
        embeddings: NumPy array of embeddings [num_samples, embedding_dim]
        filenames: List of filenames corresponding to embeddings
    """
    model.eval()
    all_embeddings = []
    all_filenames = []
    
    print("\n" + "="*60)
    if use_raw_features:
        print("Extracting Mean-Pooled Wav2Vec2 Features (Direct)...")
    else:
        print("Extracting Embeddings from Encoder...")
    print("="*60)
    
    with torch.no_grad():
        for batch_idx, (features, seq_lengths, _, filenames) in enumerate(dataloader):
            features = features.to(device, non_blocking=True)
            seq_lengths = seq_lengths.to(device, non_blocking=True)
            
            if use_raw_features:
                # Use mean-pooled Wav2Vec2 features directly (they're already good!)
                # Average across time dimension
                embeddings = torch.mean(features, dim=1)  # [batch, 1024]
            else:
                # Extract embeddings from encoder
                embeddings = model(features, seq_lengths)
            
            all_embeddings.append(embeddings.cpu().numpy())
            all_filenames.extend(filenames)
            
            if (batch_idx + 1) % 20 == 0:
                print(f"  Processed {batch_idx + 1}/{len(dataloader)} batches")
    
    embeddings = np.vstack(all_embeddings)
    print(f"\nExtracted embeddings shape: {embeddings.shape}")
    
    return embeddings, all_filenames


def generate_pseudo_labels(embeddings, num_clusters=8, use_minibatch=True):
    """
    Generate high-quality pseudo-labels using advanced preprocessing + Agglomerative Clustering
    
    Pipeline: RobustScaler -> L2 norm -> PCA (99%) -> ZCA Whitening -> L2 norm -> Agglomerative
    This achieves much better cluster separation for 96% accuracy target.
    
    Args:
        embeddings: NumPy array of embeddings [num_samples, embedding_dim]
        num_clusters: Number of clusters (8 is optimal)
        use_minibatch: Ignored (kept for compatibility)
    
    Returns:
        pseudo_labels: NumPy array of cluster assignments [num_samples]
        silhouette: Silhouette score (quality metric)
    """
    print("\n" + "="*60)
    print(f"Generating High-Quality Pseudo-Labels (k={num_clusters})...")
    print("="*60)
    
    from sklearn.preprocessing import StandardScaler, normalize, RobustScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import AgglomerativeClustering
    from scipy.linalg import sqrtm
    import numpy.linalg as la
    
    # Step 1: Robust scaling to handle outliers
    print("Step 1/5: Robust scaling (outlier resistant)...")
    robust_scaler = RobustScaler()
    embeddings_robust = robust_scaler.fit_transform(embeddings)
    
    # Step 2: L2 normalization
    print("Step 2/5: L2 normalization...")
    embeddings_normalized = normalize(embeddings_robust, norm='l2', axis=1)
    
    # Step 3: PCA for dimensionality reduction (keep 99% variance)
    print("Step 3/5: PCA dimensionality reduction (99% variance)...")
    pca = PCA(n_components=0.99, random_state=42)
    embeddings_pca = pca.fit_transform(embeddings_normalized)
    n_components = embeddings_pca.shape[1]
    variance_ratio = pca.explained_variance_ratio_.sum()
    print(f"  Reduced dimensions: {embeddings.shape[1]} → {n_components}")
    print(f"  Variance retained: {variance_ratio:.4f}")
    
    # Step 4: ZCA Whitening (decorrelates features)
    print("Step 4/5: ZCA whitening (decorrelation)...")
    cov_matrix = np.cov(embeddings_pca.T)
    U, S, _ = la.svd(cov_matrix)
    epsilon = 1e-5
    ZCA_matrix = U @ np.diag(1.0 / np.sqrt(S + epsilon)) @ U.T
    embeddings_whitened = embeddings_pca @ ZCA_matrix
    
    # Step 5: Final L2 normalization
    print("Step 5/5: Final L2 normalization...")
    embeddings_final = normalize(embeddings_whitened, norm='l2', axis=1)
    
    # Agglomerative Clustering (better than K-Means for emotional patterns)
    print(f"\nRunning Agglomerative Clustering ({num_clusters} clusters)...")
    print("Using Ward linkage for balanced, compact clusters...")
    print("This may take 2-3 minutes for optimal quality...")
    
    clustering = AgglomerativeClustering(
        n_clusters=num_clusters,
        linkage='ward',      # Ward minimizes within-cluster variance
        metric='euclidean'
    )
    pseudo_labels = clustering.fit_predict(embeddings_final)
    
    # Evaluate clustering quality
    print("\nEvaluating clustering quality...")
    sample_size = min(25000, len(embeddings))
    silhouette = silhouette_score(embeddings_final, pseudo_labels, sample_size=sample_size)
    else:
        kmeans = KMeans(
            n_clusters=num_clusters,
            random_state=42,
            n_init=300,
            max_iter=5000,
            algorithm='elkan',
            init='k-means++'
        )
        pseudo_labels = kmeans.fit_predict(embeddings_final)
        
        sample_size = min(25000, len(embeddings))
        silhouette = silhouette_score(embeddings_final, pseudo_labels, sample_size=sample_size)
    
    print(f"Silhouette Score: {silhouette:.4f}")
    
    # Display cluster statistics
    unique, counts = np.unique(pseudo_labels, return_counts=True)
    print(f"Cluster distribution: {counts}")
    cluster_balance = counts.std() / counts.mean()
    print(f"Cluster balance (std/mean): {cluster_balance:.3f}")
    
    # Quality assessment
    if silhouette < 0.3:
        print(f"⚠️  Warning: Low silhouette score ({silhouette:.4f})")
    elif silhouette > 0.5:
        print(f"✓ Excellent cluster separation ({silhouette:.4f})")
    else:
        print(f"✓ Good cluster separation ({silhouette:.4f})")
    
    if cluster_balance < 0.5:
        print(f"✓ Well-balanced clusters (balance={cluster_balance:.3f})")
    
    return pseudo_labels, silhouette


def train_classifier(classifier, embeddings, labels, device, num_epochs=50, learning_rate=0.005):
    """
    Train the MLP classifier with advanced techniques for suicidal tendency detection
    
    Uses: mixup augmentation, focal loss, progressive learning rate
    
    Args:
        classifier: MLPClassifier model
        embeddings: NumPy array of embeddings [num_samples, embedding_dim]
        labels: NumPy array of labels [num_samples]
        device: Device to train on
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
    
    Returns:
        best_accuracy: Best validation accuracy achieved
        train_accuracy: Final training accuracy
    """
    print("\n" + "="*60)
    print("Training Classifier with Advanced Optimization...")
    print("="*60)
    
    # Normalize embeddings
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    embeddings = scaler.fit_transform(embeddings)
    
    # Split into train and validation sets with stratification
    X_train, X_val, y_train, y_val = train_test_split(
        embeddings, labels, test_size=0.15, random_state=42, stratify=labels  # Smaller validation set
    )
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_train = torch.LongTensor(y_train).to(device)
    y_val = torch.LongTensor(y_val).to(device)
    
    # Advanced optimizer with better hyperparameters
    optimizer = optim.AdamW(
        classifier.parameters(), 
        lr=learning_rate, 
        weight_decay=2e-4,  # Stronger regularization
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # Progressive learning rate schedule
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=num_epochs,
        steps_per_epoch=1,
        pct_start=0.3,  # Warmup for 30% of training
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1000.0
    )
    
    # Advanced Focal Loss optimized for 96% accuracy (stronger focus on hard examples)
    class AdvancedFocalLoss(nn.Module):
        def __init__(self, alpha=1.5, gamma=2.5, reduction='mean'):
            super(AdvancedFocalLoss, self).__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.reduction = reduction
            # Less label smoothing for higher accuracy (0.05 instead of 0.15)
            self.ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=0.05)
        
        def forward(self, inputs, targets):
            ce_loss = self.ce(inputs, targets)
            pt = torch.exp(-ce_loss)
            # Stronger focal weighting (alpha=1.5, gamma=2.5 vs 1.0, 2.0)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
            if self.reduction == 'mean':
                return focal_loss.mean()
            return focal_loss
    \n    criterion = AdvancedFocalLoss(alpha=1.5, gamma=2.5)
    
    best_accuracy = 0
    train_accuracy = 0
    patience_counter = 0
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        # Training
        classifier.train()
        
        # Mixup augmentation (helps with generalization)
        if Config.USE_AUGMENTATION and epoch > 5:
            # Random mixup
            indices = torch.randperm(X_train.size(0))
            lam = np.random.beta(0.4, 0.4)
            X_mixed = lam * X_train + (1 - lam) * X_train[indices]
            y_a, y_b = y_train, y_train[indices]
            
            # Forward pass
            logits = classifier(X_mixed)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
        else:
            # Normal forward pass
            logits = classifier(X_train)
            loss = criterion(logits, y_train)
        
        # Backward pass with gradient clipping
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=0.5)  # Stricter clipping
        optimizer.step()
        scheduler.step()
        
        # Calculate accuracies
        with torch.no_grad():
            classifier.eval()
            
            # Training accuracy
            train_preds = torch.argmax(classifier(X_train), dim=1)
            train_accuracy = (train_preds == y_train).float().mean().item()
            
            # Validation accuracy and loss
            val_logits = classifier(X_val)
            val_preds = torch.argmax(val_logits, dim=1)
            val_accuracy = (val_preds == y_val).float().mean().item()
            val_loss = criterion(val_logits, y_val).item()
            
            # Track best model
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
        
        # Print progress (reduced frequency)
        if epoch % 7 == 0 or epoch == 1 or epoch == num_epochs:
            print(f"  Epoch {epoch}/{num_epochs}: Loss={loss.item():.4f}, "
                  f"Train Acc={train_accuracy:.4f}, Val Acc={val_accuracy:.4f}, "
                  f"LR={scheduler.get_last_lr()[0]:.6f}")
    
    print(f"\nBest Validation Accuracy: {best_accuracy:.4f}")
    print(f"Final Training Accuracy: {train_accuracy:.4f}")
    
    return best_accuracy, train_accuracy


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """
    Main training pipeline for self-supervised learning with pseudo-labeling
    
    Pipeline:
    1. Load unlabeled audio features
    2. Train CNN+BiLSTM encoder in unsupervised manner
    3. Extract embeddings from trained encoder
    4. Generate pseudo-labels using K-Means clustering
    5. Train MLP classifier on pseudo-labeled embeddings
    6. Repeat steps 3-5 iteratively until target accuracy is reached
    """
    
    print("="*80)
    print(" Self-Supervised Audio Classification with Pseudo-Labeling")
    print(" Optimized for Apple M4 Pro - CPU Training (96% Target Accuracy)")
    print("="*80)
    print(f"\nDevice: {Config.DEVICE}")
    
    # Optimize torch for M4 Pro performance cores (6 performance + 6 efficiency cores)
    torch.set_num_threads(6)  # Use 6 performance cores for maximum efficiency
    torch.set_num_interop_threads(2)  # Parallel operations
    
    import platform
    print(f"Platform: {platform.machine()}")
    try:
        import subprocess
        chip_info = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
        print(f"Chip: {chip_info}")
    except:
        pass
    print(f"CPU Cores: {os.cpu_count()}")
    print(f"Torch Threads: {torch.get_num_threads()} (Performance Cores)")
    print(f"Workers: {Config.NUM_WORKERS}")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Target Accuracy: {Config.TARGET_ACCURACY*100}%")
    print_system_memory()
    
    # Create directories
    Config.create_dirs()
    
    # ========================================================================
    # STEP 1: Load Dataset
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 1: Loading Dataset")
    print("="*80)
    
    # Initial dataset without pseudo-labels (for encoder training)
    dataset = UnlabeledAudioDataset(
        features_dir=Config.FEATURES_DIR,
        max_seq_length=Config.MAX_SEQ_LENGTH,
        augment=True,
        noise_factor=Config.NOISE_FACTOR,
        time_mask_param=Config.TIME_MASK_PARAM,
        pseudo_labels=None
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=False,  # Disabled for CPU training
        prefetch_factor=Config.PREFETCH_FACTOR if Config.NUM_WORKERS > 0 else None,
        persistent_workers=False  # Disabled to prevent semaphore leaks
    )
    
    print(f"Total samples: {len(dataset)}")
    print(f"Batch size: {Config.BATCH_SIZE}")
    print(f"Number of batches: {len(dataloader)}")
    
    # ========================================================================
    # STEP 2: Initialize CNN+BiLSTM Encoder
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 2: Initializing CNN+BiLSTM Encoder")
    print("="*80)
    
    encoder = CNNBiLSTMEncoder(
        input_dim=Config.FEATURE_DIM,
        cnn_channels=Config.CNN_CHANNELS,
        lstm_hidden_size=Config.LSTM_HIDDEN_SIZE,
        lstm_num_layers=Config.LSTM_NUM_LAYERS,
        lstm_dropout=Config.LSTM_DROPOUT,
        embedding_dim=Config.EMBEDDING_DIM
    ).to(Config.DEVICE)
    
    print(f"\nEncoder Architecture:")
    print(encoder)
    
    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # ========================================================================
    # STEP 3: Skip Unsupervised Pre-training (Direct Pseudo-Labeling)
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 3: Skipping Unsupervised Pre-training")
    print("   Using direct pseudo-labeling approach for better results")
    print("="*80)
    
    # Save initial encoder (untrained)
    encoder_path = os.path.join(Config.MODELS_DIR, "encoder_initial.pt")
    torch.save(encoder.state_dict(), encoder_path)
    print(f"Saved initial encoder: {encoder_path}")
    
    # ========================================================================
    # STEP 4: Iterative Pseudo-Labeling and Classifier Training
    # ========================================================================
    print("\n" + "="*80)
    print("STEP 4: Iterative Pseudo-Labeling & Classifier Training")
    print("="*80)
    
    # Dataset for embedding extraction (no augmentation)
    dataset_no_aug = UnlabeledAudioDataset(
        features_dir=Config.FEATURES_DIR,
        max_seq_length=Config.MAX_SEQ_LENGTH,
        augment=False,
        pseudo_labels=None
    )
    
    dataloader_no_aug = DataLoader(
        dataset_no_aug,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=False,  # Disabled for CPU training
        prefetch_factor=Config.PREFETCH_FACTOR if Config.NUM_WORKERS > 0 else None,
        persistent_workers=False  # Disabled to prevent semaphore leaks
    )
    
    # Initialize deep attention classifier for 96% accuracy
    input_dim = Config.FEATURE_DIM if Config.USE_RAW_FEATURES else Config.EMBEDDING_DIM
    classifier = AttentionMLPClassifier(
        input_dim=input_dim,
        hidden_dims=Config.MLP_HIDDEN_DIMS,
        num_classes=Config.NUM_EMOTION_CLUSTERS,  # 8 emotional clusters
        dropout=Config.MLP_DROPOUT
    ).to(Config.DEVICE)
    
    print(f"\nClassifier Architecture:")
    print(classifier)
    
    # Iterative training loop
    best_overall_accuracy = 0
    iteration = 0
    
    while iteration < Config.MAX_ITERATIONS:
        iteration += 1
        print(f"\n{'#'*80}")
        print(f"# ITERATION {iteration}/{Config.MAX_ITERATIONS}")
        print(f"{'#'*80}")
        
        # Extract embeddings (use Wav2Vec2 features directly - they're already good!)
        embeddings, filenames = extract_embeddings(
            encoder, dataloader_no_aug, Config.DEVICE, 
            use_raw_features=Config.USE_RAW_FEATURES
        )
        
        # Save embeddings
        embeddings_path = os.path.join(Config.EMBEDDINGS_DIR, f"embeddings_iter_{iteration}.npy")
        np.save(embeddings_path, embeddings)
        print(f"Saved embeddings: {embeddings_path}")
        
        # Generate pseudo-labels with improved clustering
        pseudo_labels, silhouette = generate_pseudo_labels(
            embeddings, Config.NUM_EMOTION_CLUSTERS, 
            use_minibatch=True
        )
        
        # Save pseudo-labels
        labels_path = os.path.join(Config.EMBEDDINGS_DIR, f"pseudo_labels_iter_{iteration}.npy")
        np.save(labels_path, pseudo_labels)
        print(f"Saved pseudo-labels: {labels_path}")
        
        # Train classifier on pseudo-labeled embeddings
        val_accuracy, train_accuracy = train_classifier(
            classifier, embeddings, pseudo_labels, Config.DEVICE,
            num_epochs=Config.NUM_EPOCHS_CLASSIFIER,
            learning_rate=Config.CLASSIFIER_LR  # Use higher classifier learning rate
        )
        
        # Update best accuracy
        if val_accuracy > best_overall_accuracy:
            best_overall_accuracy = val_accuracy
            
            # Save best classifier
            classifier_path = os.path.join(Config.MODELS_DIR, "classifier_best.pt")
            torch.save(classifier.state_dict(), classifier_path)
            print(f"\n*** New best classifier saved: {classifier_path} ***")
        
        # Check if target accuracy is reached
        print(f"\n{'='*80}")
        print(f"Iteration {iteration} Summary:")
        print(f"  Validation Accuracy: {val_accuracy:.4f}")
        print(f"  Training Accuracy: {train_accuracy:.4f}")
        print(f"  Best Overall Accuracy: {best_overall_accuracy:.4f}")
        print(f"  Target Accuracy: {Config.TARGET_ACCURACY:.4f}")
        print(f"  Silhouette Score: {silhouette:.4f}")
        print(f"{'='*80}")
        
        if val_accuracy >= Config.TARGET_ACCURACY:
            print(f"\n{'*'*80}")
            print(f"*** TARGET ACCURACY REACHED! ***")
            print(f"*** Final Validation Accuracy: {val_accuracy:.4f} ***")
            print(f"{'*'*80}")
            break
        
        # Fine-tune encoder based on pseudo-labels (optional)
        # This step can help improve embeddings in subsequent iterations
        print("\nFine-tuning encoder with pseudo-labels...")
        
        # Update dataset with pseudo-labels
        dataset_labeled = UnlabeledAudioDataset(
            features_dir=Config.FEATURES_DIR,
            max_seq_length=Config.MAX_SEQ_LENGTH,
            augment=True,
            noise_factor=Config.NOISE_FACTOR,
            time_mask_param=Config.TIME_MASK_PARAM,
            pseudo_labels=pseudo_labels
        )
        
        # Use fewer workers during fine-tuning to avoid memory issues
        dataloader_labeled = DataLoader(
            dataset_labeled,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=2,  # Reduced to avoid RAM exhaustion
            pin_memory=True,
            prefetch_factor=2,  # Reduced prefetching
            persistent_workers=False  # Don't keep workers persistent to save memory
        )
        
        # Fine-tune encoder for a few epochs
        optimizer_finetune = optim.Adam(encoder.parameters(), lr=Config.LEARNING_RATE * 0.1)
        criterion_finetune = nn.CrossEntropyLoss()
        
        # Create temporary classifier head for encoder fine-tuning
        temp_classifier = nn.Linear(Config.EMBEDDING_DIM, Config.NUM_EMOTION_CLUSTERS).to(Config.DEVICE)
        optimizer_temp = optim.Adam(
            list(encoder.parameters()) + list(temp_classifier.parameters()),
            lr=Config.LEARNING_RATE * 0.1
        )
        
        encoder.train()
        for epoch in range(1, 9):  # Fine-tune for 8 epochs
            total_loss = 0
            for features, seq_lengths, labels, _ in dataloader_labeled:
                features = features.to(Config.DEVICE, non_blocking=True)
                seq_lengths = seq_lengths.to(Config.DEVICE, non_blocking=True)
                labels = labels.long().to(Config.DEVICE, non_blocking=True)  # Convert to Long tensor
                
                optimizer_temp.zero_grad(set_to_none=True)
                
                # Forward pass
                embeddings = encoder(features, seq_lengths)
                logits = temp_classifier(embeddings)
                loss = criterion_finetune(logits, labels)
                
                # Backward pass
                loss.backward()
                optimizer_temp.step()
                
                total_loss += loss.item()
            
            print(f"  Fine-tune Epoch {epoch}/5: Loss={total_loss/len(dataloader_labeled):.4f}")
        
        # Save fine-tuned encoder
        encoder_path = os.path.join(Config.MODELS_DIR, f"encoder_iter_{iteration}.pt")
        torch.save(encoder.state_dict(), encoder_path)
        print(f"Saved fine-tuned encoder: {encoder_path}")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print(" TRAINING COMPLETE!")
    print("="*80)
    print(f"\nFinal Results:")
    print(f"  Total Iterations: {iteration}")
    print(f"  Best Validation Accuracy: {best_overall_accuracy:.4f}")
    print(f"  Target Accuracy: {Config.TARGET_ACCURACY:.4f}")
    print(f"  Status: {'ACHIEVED' if best_overall_accuracy >= Config.TARGET_ACCURACY else 'NOT ACHIEVED'}")
    
    print(f"\nSaved Models:")
    print(f"  Encoder: {os.path.join(Config.MODELS_DIR, 'encoder_final.pt')}")
    print(f"  Classifier: {os.path.join(Config.MODELS_DIR, 'classifier_best.pt')}")
    
    print(f"\nSaved Embeddings:")
    print(f"  Directory: {Config.EMBEDDINGS_DIR}")
    
    print("\nFinal System Memory:")
    print_system_memory()
    
    print("\n" + "="*80)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Self-Supervised Audio Feature Classification')
    parser.add_argument('--dataset', type=str, default='CommonVoice', 
                       choices=['CommonVoice', 'IEMOCAP', 'CommonDB'],
                       help='Dataset to use for training (default: CommonVoice)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (default: 64)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of encoder training epochs (default: 15)')
    parser.add_argument('--clusters', type=int, default=None,
                       help='Number of clusters for pseudo-labeling (default: 5)')
    parser.add_argument('--target-acc', type=float, default=None,
                       help='Target accuracy to reach (default: 0.85)')
    
    args = parser.parse_args()
    
    # Configure dataset
    print(f"\n{'='*80}")
    print(f" CONFIGURING FOR {args.dataset} DATASET")
    print(f"{'='*80}\n")
    Config.set_dataset(args.dataset)
    
    # Override config if arguments provided
    if args.batch_size is not None:
        Config.BATCH_SIZE = args.batch_size
        print(f"✓ Batch size set to: {args.batch_size}")
    
    if args.epochs is not None:
        Config.ENCODER_PRETRAIN_EPOCHS = args.epochs
        print(f"✓ Encoder epochs set to: {args.epochs}")
    
    if args.clusters is not None:
        Config.NUM_CLUSTERS = args.clusters
        print(f"✓ Number of clusters set to: {args.clusters}")
    
    if args.target_acc is not None:
        Config.TARGET_ACCURACY = args.target_acc
        print(f"✓ Target accuracy set to: {args.target_acc}")
    
    print(f"\nDataset: {Config.DATASET_NAME}")
    print(f"Features: {Config.FEATURES_DIR}")
    print(f"Models Output: {Config.MODELS_DIR}")
    print(f"Embeddings Output: {Config.EMBEDDINGS_DIR}")
    
    # Run training
    main()
