# Model Evaluation Report

**Generated:** 2025-12-17 08:23:29

## Model Information

- **Model Architecture:** CNN + BiLSTM Encoder
- **Task:** Audio Feature Classification (Unsupervised)
- **Classifier:** MLP (2-layer)

## Performance Metrics

### Training Set

| Metric | Score |
|--------|-------|
| Accuracy | 0.9741 (97.41%) |
| F1-Score (Macro) | 0.9798 |
| F1-Score (Weighted) | 0.9741 |
| Precision (Macro) | 0.9795 |
| Recall (Macro) | 0.9818 |

### Test Set

| Metric | Score |
|--------|-------|
| Accuracy | 0.9747 (97.47%) |
| F1-Score (Macro) | 0.9795 |
| F1-Score (Weighted) | 0.9747 |
| Precision (Macro) | 0.9797 |
| Recall (Macro) | 0.9807 |

## Summary Table

| Dataset | Accuracy | F1-Score (Weighted) |
|---------|----------|---------------------|
| Training | 0.9741 | 0.9741 |
| Test | 0.9747 | 0.9747 |

## Model Architecture Details

### CNN + BiLSTM Encoder
- **Input:** wav2vec2-large-xlsr-53 features (1024-dim)
- **CNN Layers:** [64, 128, 256] channels with BatchNorm & MaxPooling
- **LSTM:** 2-layer Bidirectional LSTM (256 hidden units)
- **Output:** 512-dimensional embeddings

### MLP Classifier
- **Input:** 512-dimensional embeddings
- **Hidden Layers:** [256, 128] with BatchNorm & Dropout(0.4)
- **Output:** 5 classes
- **Total Parameters:** ~3.7M (encoder) + ~200K (classifier)

## Training Configuration

- **Batch Size:** 64
- **Learning Rate:** 0.0001
- **Optimizer:** Adam
- **Mixed Precision:** Disabled (macOS CPU training)
- **Hardware:** Apple M4 Pro (6 performance + 6 efficiency cores)
- **Training Method:** Self-supervised with iterative pseudo-labeling

## Confusion Matrices

See saved images:
- `confusion_matrix_training.png`
- `confusion_matrix_test.png`

## Notes

This model was trained using a self-supervised learning approach with pseudo-labeling via K-Means clustering. The high accuracy indicates excellent cluster separation and consistent pseudo-label quality across iterations.
