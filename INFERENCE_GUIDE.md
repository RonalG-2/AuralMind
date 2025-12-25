# 🚀 Inference Guide - AuralMind Model

**Quick guide for loading and using the trained AuralMind model for audio emotion detection.**

---

## 📋 Prerequisites

### Required Files
From `models_CommonVoice/`:
- **encoder_final.pt** - Trained encoder
- **classifier_best.pt** - Trained classifier

### Dependencies
```bash
pip install torch torchaudio transformers soundfile numpy
```

See `requirements.txt` for complete list with versions.

---

## 🔧 Model Architecture Classes

Before loading the model, you need the architecture definitions. Copy these classes:

```python
import torch
import torch.nn as nn

class CNNBiLSTMEncoder(nn.Module):
    """CNN + BiLSTM encoder for audio feature extraction"""
    def __init__(self, input_dim=1024, hidden_dim=256, num_layers=2, embedding_dim=512, dropout=0.3):
        super().__init__()
        
        # CNN layers
        self.cnn = nn.Sequential(
            # Layer 1
            nn.Conv1d(input_dim, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
            
            # Layer 2
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
            
            # Layer 3
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(dropout),
        )
        
        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Projection to embedding space
        self.projection = nn.Linear(hidden_dim * 2, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        x = self.cnn(x)        # (batch, 256, reduced_seq_len)
        x = x.transpose(1, 2)  # (batch, reduced_seq_len, 256)
        
        lstm_out, _ = self.lstm(x)
        embeddings = self.projection(lstm_out[:, -1, :])  # Use last timestep
        embeddings = self.layer_norm(embeddings)
        
        return embeddings


class MLPClassifier(nn.Module):
    """MLP classifier for emotion/risk classification"""
    def __init__(self, input_dim=512, hidden_dims=[256, 128], num_classes=5, dropout=0.4):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.classifier(x)
```

---

## 📥 Loading the Model

### Option 1: Load Encoder + Classifier Separately

```python
import torch

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize models
encoder = CNNBiLSTMEncoder(
    input_dim=1024,
    hidden_dim=256,
    num_layers=2,
    embedding_dim=512,
    dropout=0.3
)

classifier = MLPClassifier(
    input_dim=512,
    hidden_dims=[256, 128],
    num_classes=5,
    dropout=0.4
)

# Load weights
encoder.load_state_dict(torch.load('models_CommonVoice/encoder_final.pt', map_location=device))
classifier.load_state_dict(torch.load('models_CommonVoice/classifier_best.pt', map_location=device))

# Set to evaluation mode
encoder.eval()
classifier.eval()

# Move to device
encoder.to(device)
classifier.to(device)

print("✅ Models loaded successfully!")
```

### Option 2: Complete Inference Pipeline

```python
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import soundfile as sf
import numpy as np

# Load wav2vec2 feature extractor
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
feature_extractor = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53")
feature_extractor.eval()
feature_extractor.to(device)

def load_audio(audio_path, target_sr=16000):
    """Load and preprocess audio file"""
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Resample if needed
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
        waveform = resampler(waveform)
    
    return waveform.squeeze()

def extract_features(audio_path):
    """Extract wav2vec2 features from audio file"""
    # Load audio
    waveform = load_audio(audio_path)
    
    # Process with wav2vec2
    inputs = processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)
    
    with torch.no_grad():
        features = feature_extractor(input_values).last_hidden_state
    
    return features  # Shape: (1, seq_len, 1024)

def predict_emotion(audio_path):
    """Complete prediction pipeline"""
    # Extract features
    features = extract_features(audio_path)
    
    # Get embeddings
    with torch.no_grad():
        embeddings = encoder(features)
        logits = classifier(embeddings)
        probabilities = torch.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1)
    
    return {
        'predicted_class': predicted_class.item(),
        'probabilities': probabilities.cpu().numpy()[0],
        'embeddings': embeddings.cpu().numpy()[0]  # For visualization
    }

# Example usage
result = predict_emotion('path/to/audio.wav')
print(f"Predicted Class: {result['predicted_class']}")
print(f"Probabilities: {result['probabilities']}")
```

---

## 🎯 Batch Prediction

For processing multiple files:

```python
def predict_batch(audio_paths, batch_size=16):
    """Process multiple audio files efficiently"""
    results = []
    
    for i in range(0, len(audio_paths), batch_size):
        batch_paths = audio_paths[i:i+batch_size]
        batch_features = []
        
        # Extract features for batch
        for path in batch_paths:
            features = extract_features(path)
            batch_features.append(features)
        
        # Stack and predict
        batch_features = torch.cat(batch_features, dim=0)
        
        with torch.no_grad():
            embeddings = encoder(batch_features)
            logits = classifier(embeddings)
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)
        
        # Store results
        for j, path in enumerate(batch_paths):
            results.append({
                'file': path,
                'predicted_class': predictions[j].item(),
                'probabilities': probabilities[j].cpu().numpy()
            })
    
    return results

# Example
audio_files = ['audio1.wav', 'audio2.wav', 'audio3.wav']
results = predict_batch(audio_files)
```

---

## 📊 Interpreting Results

### Class Labels
The model outputs 5 pseudo-labeled classes (0-4). These were learned during self-supervised training:
- **Class 0-4:** Emotion/risk categories (unlabeled clustering)
- Probabilities sum to 1.0

### Example Output
```python
{
    'predicted_class': 2,
    'probabilities': array([0.05, 0.12, 0.68, 0.10, 0.05]),
    'embeddings': array([...])  # 512-dim vector
}
```

**Interpretation:** The audio is most likely Class 2 (68% confidence).

---

## 💡 Tips & Best Practices

### Performance Optimization
```python
# Enable GPU inference
torch.backends.cudnn.benchmark = True

# Use torch.compile (PyTorch 2.0+)
encoder = torch.compile(encoder)
classifier = torch.compile(classifier)

# Half precision for faster inference (if GPU supports)
encoder = encoder.half()
classifier = classifier.half()
```

### Error Handling
```python
def safe_predict(audio_path):
    try:
        result = predict_emotion(audio_path)
        return result
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None
```

### Audio Quality
- **Minimum duration:** 1-2 seconds recommended
- **Maximum duration:** Model handles variable lengths
- **Sample rate:** Will be resampled to 16kHz automatically
- **Noise:** Pre-enhancement with DeepFilterNet improves accuracy

---

## 🔍 Feature Extraction Only

If you only need 512-dim embeddings (no classification):

```python
def get_embeddings(audio_path):
    """Extract 512-dimensional embeddings"""
    features = extract_features(audio_path)
    
    with torch.no_grad():
        embeddings = encoder(features)
    
    return embeddings.cpu().numpy()

# Use for similarity search, clustering, etc.
embeddings = get_embeddings('audio.wav')
```

---

## 🐛 Troubleshooting

### Issue: Out of Memory
```python
# Use smaller batch sizes
batch_size = 8  # Instead of 16

# Clear cache between batches
torch.cuda.empty_cache()
```

### Issue: Slow Processing
```python
# Check device
print(f"Using device: {device}")

# Verify GPU utilization
# nvidia-smi
```

### Issue: Model Files Not Found
```python
# Verify paths
import os
assert os.path.exists('models_CommonVoice/encoder_final.pt')
assert os.path.exists('models_CommonVoice/classifier_best.pt')
```

---

## 📚 Additional Resources

- **Full configuration:** See `model_config.yaml`
- **Training details:** See `model_card.md`
- **Evaluation metrics:** See `models_CommonVoice/EVALUATION_REPORT.md`
- **Architecture details:** See `README.md`

---

## 📞 Support

For issues or questions:
1. Check `model_card.md` for limitations
2. Review training configuration in `model_config.yaml`
3. Consult evaluation report for expected performance

---

*Last updated: December 25, 2025*
