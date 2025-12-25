# 📁 Project Structure - AuralMind

**Complete overview of the DED-main project structure and file purposes.**

> Last updated: December 25, 2025

---

## 🎯 Quick Navigation

- **Models:** [models_CommonVoice/](#models_commonvoice-trained-models)
- **Source Code:** [src/](#src-source-code)
- **Documentation:** [Documentation Files](#-documentation-files)
- **What to Keep:** See [SAFE_TO_DELETE.md](SAFE_TO_DELETE.md)

---

## 📊 Directory Tree (Essential Files)

```
DED-main/
├── 📄 Documentation
│   ├── README.md                       # Project overview & setup guide
│   ├── model_card.md                   # Model documentation (Hugging Face style)
│   ├── model_config.yaml               # Technical configuration
│   ├── INFERENCE_GUIDE.md              # How to use the model
│   ├── PROJECT_STRUCTURE.md            # This file
│   └── SAFE_TO_DELETE.md               # Space cleanup guide
│
├── 📦 Dependencies
│   ├── requirements.txt                # Core dependencies (inference)
│   ├── requirements_gpu.txt            # GPU training dependencies
│   └── requirements_training.txt       # Full training dependencies
│
├── 🧪 Utility Scripts
│   ├── check_environment.py            # Verify Python environment
│   ├── verify_gpu.py                   # Check GPU availability
│   └── organize_librispeech.py         # Dataset organization (optional)
│
├── 🤖 models_CommonVoice/              # MAIN MODEL OUTPUTS ⭐
│   ├── encoder_final.pt                # Final trained encoder (USE THIS)
│   ├── classifier_best.pt              # Best classifier (USE THIS)
│   ├── EVALUATION_REPORT.md            # Detailed metrics report
│   ├── evaluation_results.json         # Metrics in JSON format
│   ├── classification_report.txt       # Sklearn classification report
│   ├── confusion_matrix_test.png       # Test set confusion matrix
│   ├── confusion_matrix_training.png   # Training set confusion matrix
│   ├── CommonVoice_training_analysis.png  # Training curves
│   ├── encoder_initial.pt              # (Can delete)
│   ├── encoder_iter_1.pt               # (Can delete)
│   ├── encoder_iter_2.pt               # (Can delete)
│   └── encoder_epoch_10.pt             # (Can delete)
│
├── 🤖 models_IEMOCAP/                  # Secondary model (if trained)
│   └── (Similar structure to models_CommonVoice/)
│
├── 💾 src/                             # SOURCE CODE
│   ├── self_supervised_training.py     # Main training pipeline
│   ├── evaluate_model.py               # Model evaluation
│   ├── feature_extraction.py           # Audio → wav2vec2 features
│   ├── audio_preprocessing.py          # Audio cleaning (DeepFilterNet)
│   ├── visualize_training.py           # Generate plots & analysis
│   ├── validate_dataset.py             # Dataset validation
│   ├── resume_training.py              # Resume interrupted training
│   ├── gpu_benchmark.py                # GPU performance test
│   ├── verify_wav2vec2_deps.py         # Check wav2vec2 setup
│   ├── self_supervised_training_macos.py  # macOS-specific version
│   └── self_supervised_training_backup.py # Backup (can delete)
│
├── 🗂️ audio_data/                      # RAW DATA (can delete after training)
│   ├── commonvoice_clean/              # Preprocessed audio files
│   ├── commonvoice_features/           # Extracted .npy features
│   ├── iemocap_clean/                  # Preprocessed audio files
│   └── iemocap_features/               # Extracted .npy features
│
├── 🗄️ database/                        # ORIGINAL DATASETS (can delete)
│   ├── CommonVoice DB/                 # Raw CommonVoice dataset
│   └── IEMOCAP/                        # Raw IEMOCAP dataset
│
├── 📊 embeddings_CommonVoice/          # INTERMEDIATE (can delete)
│   ├── embeddings_iter_1.npy           # Training iteration embeddings
│   ├── embeddings_iter_2.npy
│   ├── embeddings_iter_3.npy
│   ├── pseudo_labels_iter_1.npy        # Pseudo-labels per iteration
│   ├── pseudo_labels_iter_2.npy
│   └── pseudo_labels_iter_3.npy
│
└── 📊 embeddings_IEMOCAP/              # INTERMEDIATE (can delete)
    └── (Similar to embeddings_CommonVoice/)
```

---

## 📄 Documentation Files

### Core Documentation

#### [README.md](README.md)
**Purpose:** Complete project guide  
**Contents:**
- Setup instructions
- Training pipeline
- Quick start commands
- Performance results
- GPU requirements

**When to use:** First-time setup, understanding the project

---

#### [model_card.md](model_card.md)
**Purpose:** Model documentation (Hugging Face Model Card format)  
**Contents:**
- Model architecture details
- Training methodology
- Performance metrics (97.47% accuracy)
- Intended use cases
- Limitations & ethics
- Citation format

**When to use:** 
- Publishing research papers
- Sharing model with others
- Understanding model capabilities

---

#### [model_config.yaml](model_config.yaml)
**Purpose:** Technical configuration reference  
**Contents:**
- All hyperparameters
- Architecture specifications
- Training settings
- Dependencies list
- Performance benchmarks

**When to use:**
- Reproducing training
- Understanding architecture
- Comparing with other models

---

#### [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md)
**Purpose:** How to load and use the model  
**Contents:**
- Complete inference code
- Model loading examples
- Batch prediction
- Troubleshooting
- Performance tips

**When to use:**
- Deploying the model
- Running predictions
- Integrating into applications

---

#### [SAFE_TO_DELETE.md](SAFE_TO_DELETE.md)
**Purpose:** Space cleanup guide  
**Contents:**
- Files safe to delete
- Space savings estimates
- Deletion commands
- What to keep for publication

**When to use:**
- Freeing disk space
- Archiving the project
- Preparing for publication

---

#### [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) *(This file)*
**Purpose:** Project organization reference  
**Contents:**
- Directory tree
- File descriptions
- Navigation guide

**When to use:**
- Understanding project layout
- Finding specific files
- Onboarding new collaborators

---

## 🤖 models_CommonVoice/ (Trained Models)

### Essential Files (KEEP THESE)

#### encoder_final.pt (~50 MB)
**What it is:** Final trained CNN + BiLSTM encoder  
**When trained:** December 17, 2025  
**Architecture:** 3.7M parameters (1024→512 dimensions)  
**Use for:** Feature extraction, inference  
**Status:** ✅ Ready for production

---

#### classifier_best.pt (~10 MB)
**What it is:** Best performing MLP classifier  
**Architecture:** 512→256→128→5 classes  
**Accuracy:** 97.47% on test set  
**Use for:** Classification, inference  
**Status:** ✅ Ready for production

---

#### EVALUATION_REPORT.md
**What it is:** Comprehensive evaluation metrics  
**Contents:**
- Training & test accuracy
- F1-scores, precision, recall
- Confusion matrix analysis
- Model architecture summary

---

#### evaluation_results.json
**What it is:** Machine-readable metrics  
**Format:** JSON  
**Contents:** Same as EVALUATION_REPORT.md but structured  
**Use for:** Programmatic access, comparisons

---

#### classification_report.txt
**What it is:** Scikit-learn classification report  
**Contents:** Per-class precision, recall, F1-score

---

#### Visualizations (PNG files)
- **confusion_matrix_test.png** - Test set predictions
- **confusion_matrix_training.png** - Training set predictions
- **CommonVoice_training_analysis.png** - Loss & accuracy curves

---

### Intermediate Files (Can Delete)

- **encoder_initial.pt** - Pre-training starting point
- **encoder_iter_1.pt** - After 1st pseudo-labeling iteration
- **encoder_iter_2.pt** - After 2nd iteration
- **encoder_epoch_10.pt** - Training checkpoint

**Space saved by deleting:** ~150-300 MB

---

## 💾 src/ (Source Code)

### Training & Evaluation

#### self_supervised_training.py ⭐
**Purpose:** Main training pipeline  
**What it does:**
- Loads preprocessed features
- Trains CNN + BiLSTM encoder
- Performs iterative pseudo-labeling
- Saves models and metrics
**Command:** `python self_supervised_training.py --dataset CommonVoice`

---

#### evaluate_model.py
**Purpose:** Model evaluation  
**What it does:**
- Loads trained models
- Computes metrics (accuracy, F1, etc.)
- Generates confusion matrices
- Saves evaluation reports
**Command:** `python evaluate_model.py --dataset CommonVoice`

---

#### visualize_training.py
**Purpose:** Generate visualizations  
**What it does:**
- Plots training curves
- Creates comparative analysis
- Generates confusion matrices
**Command:** `python visualize_training.py --dataset both`

---

### Data Processing

#### feature_extraction.py
**Purpose:** Extract wav2vec2 features  
**What it does:**
- Loads audio files
- Extracts 1024-dim features using wav2vec2
- Saves as .npy files
**Command:** `python feature_extraction.py --dataset CommonVoice`

---

#### audio_preprocessing.py
**Purpose:** Clean audio files  
**What it does:**
- Noise reduction (DeepFilterNet 3)
- Resampling to 16kHz
- Normalization
**Command:** `python audio_preprocessing.py`

---

#### validate_dataset.py
**Purpose:** Check dataset integrity  
**What it does:**
- Validates audio files
- Removes corrupted files
- Reports statistics
**Command:** `python validate_dataset.py --dataset CommonVoice`

---

### Utilities

#### gpu_benchmark.py
**Purpose:** Test GPU performance  
**What it does:**
- Benchmarks training speed
- Tests mixed precision
- Memory usage analysis

---

#### verify_gpu.py
**Purpose:** Check GPU availability  
**What it does:**
- Detects CUDA devices
- Reports GPU specifications
- Verifies CUDA installation

---

#### check_environment.py
**Purpose:** Verify Python setup  
**What it does:**
- Checks Python version
- Validates dependencies
- Reports missing packages

---

## 📦 Dependencies

### requirements.txt ⭐
**Purpose:** Core dependencies for inference  
**Contains:** Minimal packages needed to load and use the model  
**Use for:** Deployment, production

---

### requirements_gpu.txt
**Purpose:** GPU-specific training dependencies  
**Contains:** CUDA, cuDNN, GPU-accelerated libraries  
**Use for:** Training on NVIDIA GPUs

---

### requirements_training.txt
**Purpose:** Complete training environment  
**Contains:** All packages for full training pipeline  
**Use for:** Training from scratch

---

## 🗂️ Large Data Folders (Can Delete)

### audio_data/ (~5-20 GB)
**Purpose:** Preprocessed audio & features  
**Safe to delete:** ✅ YES after training  
**Contains:**
- `commonvoice_clean/` - Cleaned WAV files
- `commonvoice_features/` - Extracted .npy features
- `iemocap_clean/` - Cleaned WAV files
- `iemocap_features/` - Extracted .npy features

---

### database/ (~10-50 GB)
**Purpose:** Original raw datasets  
**Safe to delete:** ✅ YES after preprocessing  
**Contains:**
- `CommonVoice DB/` - Downloaded CommonVoice
- `IEMOCAP/` - Downloaded IEMOCAP

---

### embeddings_CommonVoice/ (~100-500 MB)
**Purpose:** Training iteration embeddings  
**Safe to delete:** ✅ YES after training  
**Contains:**
- `embeddings_iter_*.npy` - 512-dim embeddings per iteration
- `pseudo_labels_iter_*.npy` - Cluster labels per iteration

---

## 📊 Typical File Sizes

| File/Folder | Size | Keep? |
|-------------|------|-------|
| encoder_final.pt | ~50 MB | ✅ YES |
| classifier_best.pt | ~10 MB | ✅ YES |
| Visualizations (PNG) | ~2 MB total | ✅ YES |
| Documentation (MD) | ~100 KB | ✅ YES |
| Source code (src/) | ~500 KB | ✅ YES |
| audio_data/ | 5-20 GB | ❌ DELETE |
| database/ | 10-50 GB | ❌ DELETE |
| embeddings_*/ | 100-700 MB | ❌ DELETE |
| Intermediate models | 150-300 MB | ❌ DELETE |

---

## 🎯 Use Cases & Required Files

### For Publication / Research Paper
**Keep:**
- ✅ `models_CommonVoice/` (encoder_final.pt, classifier_best.pt, reports)
- ✅ All documentation (MD files)
- ✅ Visualizations (PNG files)
- ✅ `model_config.yaml`

**Delete:**
- ❌ `audio_data/`, `database/`, `embeddings_*/`
- ❌ Intermediate model checkpoints

**Final size:** ~200-500 MB

---

### For Demo / Presentation
**Keep:**
- ✅ `models_CommonVoice/` (final models + visualizations)
- ✅ `INFERENCE_GUIDE.md`, `model_card.md`
- ✅ `src/` (for code review)

**Delete:**
- ❌ All data folders
- ❌ Training scripts (keep only inference-related)

**Final size:** ~100-300 MB

---

### For Retraining / Active Development
**Keep:**
- ✅ Everything initially
- ✅ `audio_data/commonvoice_features/` (preprocessed)
- ✅ All source code

**Delete:**
- ⚠️ `database/` only if you have backups
- ⚠️ `audio_data/commonvoice_clean/` if features are extracted

---

### For Long-term Archive
**Keep:**
- ✅ Final models only (encoder_final.pt, classifier_best.pt)
- ✅ All documentation
- ✅ Evaluation reports & visualizations
- ✅ Source code

**Compress:** 
```bash
tar -czf DED-main-archive.tar.gz models_CommonVoice/ src/ *.md *.yaml requirements.txt
```

**Final archive:** ~100-200 MB

---

## 🔍 Finding Specific Information

| Need to know... | Check this file |
|----------------|----------------|
| Model architecture | [model_config.yaml](model_config.yaml) |
| How to use model | [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md) |
| Training results | [models_CommonVoice/EVALUATION_REPORT.md](models_CommonVoice/EVALUATION_REPORT.md) |
| Setup instructions | [README.md](README.md) |
| What to delete | [SAFE_TO_DELETE.md](SAFE_TO_DELETE.md) |
| Limitations | [model_card.md](model_card.md) |
| Hyperparameters | [model_config.yaml](model_config.yaml) |

---

## 📞 Quick References

### Model Performance
- **Test Accuracy:** 97.47%
- **F1-Score:** 0.9795 (macro)
- **Training Time:** ~4 hours
- **Parameters:** 3.7M

### Key Technologies
- **Framework:** PyTorch 2.0+
- **Feature Extraction:** Wav2Vec2 (facebook/wav2vec2-large-xlsr-53)
- **Architecture:** CNN + BiLSTM + MLP
- **Training Method:** Self-supervised pseudo-labeling

---

## 🚀 Next Steps

1. **Review** [model_card.md](model_card.md) for model details
2. **Read** [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md) to use the model
3. **Check** [SAFE_TO_DELETE.md](SAFE_TO_DELETE.md) to free space
4. **Refer** [model_config.yaml](model_config.yaml) for technical specs

---

*This structure is designed for easy navigation, publication, and long-term maintenance.*

*Last updated: December 25, 2025*
