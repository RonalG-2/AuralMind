# Model Card — AuralMind Audio Emotion Detection

> **Version:** 1.0  
> **Last Updated:** December 25, 2025  
> **Training Date:** December 17, 2025

## Model Overview

**AuralMind** is a self-supervised audio classification model designed to detect emotional patterns and potential risk indicators from voice recordings.

### Architecture
- **Encoder:** CNN + BiLSTM hybrid (3.7M parameters)
  - 3-layer CNN (64→128→256 channels) with BatchNorm & MaxPooling
  - 2-layer Bidirectional LSTM (256 hidden units per direction)
  - Output: 512-dimensional embeddings
- **Classifier:** 2-layer MLP (512→256→128→5 classes)
- **Training Method:** Self-supervised learning with iterative pseudo-labeling

### Datasets
- **Primary:** CommonVoice (51,070 samples) - **97.47% test accuracy**
- **Secondary:** IEMOCAP (9,642 samples) - 97.05% test accuracy

---

## Intended Use

### Primary Applications
- **Research:** Speech emotion recognition and mental health research
- **Assistive Analysis:** Voice-based emotion detection for conversational AI
- **Educational:** Study of self-supervised learning techniques

### ⚠️ Limitations & Warnings
- **NOT for clinical diagnosis** - This is a research tool, not medical software
- **NOT standalone decision-making** - Requires human oversight
- **English language only** - Trained on English voice samples
- **Dataset bias** - Performance may vary across demographics

---

## Training Details

### Feature Extraction
- **Pre-trained Model:** facebook/wav2vec2-large-xlsr-53
- **Feature Dimension:** 1024-dimensional embeddings
- **Preprocessing:** 
  - DeepFilterNet 3 speech enhancement
  - Resampling to 16kHz
  - Normalization

### Training Configuration
- **Method:** Self-supervised learning with iterative pseudo-labeling
- **Iterations:** 3 cycles (converged at iteration 2)
- **Target Accuracy:** 95% (exceeded with 97.47%)

#### Hyperparameters
- **Batch Size:** 64
- **Learning Rate:** 0.0001
- **Optimizer:** Adam (weight_decay=0.0001)
- **Encoder Pre-training:** 15 epochs (TripletLoss, margin=1.0)
- **Classifier Training:** 15 epochs per iteration (CrossEntropyLoss)
- **Mixed Precision:** FP16 enabled
- **Training Time:** ~4 hours on NVIDIA GPU

---

## Performance Metrics

### CommonVoice Dataset Results

#### Training Set
| Metric | Score |
|--------|-------|
| **Accuracy** | **97.41%** |
| F1-Score (Macro) | 0.9798 |
| F1-Score (Weighted) | 0.9741 |
| Precision (Macro) | 0.9795 |
| Recall (Macro) | 0.9818 |

#### Test Set
| Metric | Score |
|--------|-------|
| **Accuracy** | **97.47%** |
| F1-Score (Macro) | 0.9795 |
| F1-Score (Weighted) | 0.9747 |
| Precision (Macro) | 0.9797 |
| Recall (Macro) | 0.9807 |

### Key Achievements
✅ **97%+ accuracy** on both training and test sets  
✅ **Minimal overfitting** (test accuracy > training accuracy)  
✅ **Balanced performance** across all metrics  
✅ **Fast convergence** (2 iterations to target accuracy)

See `models_CommonVoice/EVALUATION_REPORT.md` for detailed analysis.

---

## Model Files & Usage

### Saved Models (in `models_CommonVoice/`)
- **encoder_final.pt** - Final encoder after all iterations *(recommended)*
- **classifier_best.pt** - Best performing classifier *(recommended)*
- encoder_iter_1.pt, encoder_iter_2.pt - Intermediate checkpoints
- encoder_initial.pt - Initial encoder state

### For Inference
Use `encoder_final.pt` + `classifier_best.pt` for production/demo  
See `INFERENCE_GUIDE.md` for usage examples

---

## Technical Specifications

### Input Requirements
- **Format:** WAV audio files
- **Sample Rate:** 16 kHz
- **Duration:** Variable (padding/truncation handled internally)
- **Channels:** Mono (stereo converted automatically)

### Output
- **Classes:** 5 emotion/risk categories (pseudo-labeled)
- **Format:** Probability distribution over classes
- **Embedding:** Optional 512-dim feature vector extraction

---

## Limitations & Ethical Considerations

### Technical Limitations
1. **Language Dependency** - Trained only on English; other languages untested
2. **Dataset Bias** - May reflect biases in CommonVoice/IEMOCAP demographics
3. **Audio Quality** - Performance degrades with very noisy recordings
4. **Context Ignorance** - No understanding of semantic content or context

### Ethical Guidelines
⚠️ **Privacy:** Always obtain consent before analyzing voice data  
⚠️ **Transparency:** Disclose AI usage to end users  
⚠️ **Professional Oversight:** Never use for medical diagnosis without expert review  
⚠️ **Bias Awareness:** Test across diverse populations before deployment  
⚠️ **Data Security:** Handle sensitive audio data with appropriate safeguards

---

## Dependencies

```
torch>=2.0.0
torchaudio>=2.0.0
transformers>=4.30.0
numpy>=1.24.0
scikit-learn>=1.3.0
soundfile>=0.12.0
```

See `requirements.txt` for complete list.

---

## Citation

```bibtex
@misc{auralmind2025,
  title={AuralMind: Self-Supervised Audio Emotion Detection},
  author={Ronal Ghosh},
  year={2025},
  note={Self-supervised learning with CNN + BiLSTM architecture, 
        achieving 97%+ accuracy on CommonVoice dataset}
}
```

---

## License & Contact

**License:** MIT *(update as needed)*  
**Configuration:** See `model_config.yaml` for complete technical specifications  
**Project Repository:** *(add your repository URL)*

---

*Last validated: December 25, 2025*