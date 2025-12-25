# 🗑️ Safe to Delete - Space Cleanup Guide

**This document lists all files and folders that can be safely deleted to save disk space.**

> ⚠️ **IMPORTANT:** Make backups before deleting if you're unsure!

---

## ✅ SAFE TO DELETE (Large Space Savings)

### 1. **audio_data/** (~several GB)
**Purpose:** Raw and processed audio files, feature extractions  
**Safe to delete:** ✅ YES - Models are already trained  
**Space saved:** ~5-20 GB (depends on dataset size)

```
audio_data/
├── commonvoice_clean/          # Cleaned audio files
├── commonvoice_features/       # Extracted .npy feature files
├── iemocap_clean/              # Cleaned audio files
└── iemocap_features/           # Extracted .npy feature files
```

**Why safe:** 
- All features have been extracted and used for training
- Models are saved and don't need raw audio anymore
- Can be regenerated if you have original datasets

---

### 2. **database/** (~several GB)
**Purpose:** Original raw datasets  
**Safe to delete:** ✅ YES - Already preprocessed  
**Space saved:** ~10-50 GB (depends on datasets)

```
database/
├── CommonVoice DB/             # Original CommonVoice dataset
└── IEMOCAP/                    # Original IEMOCAP dataset
```

**Why safe:**
- Raw audio has been preprocessed and moved to audio_data/
- Models are trained, no need for original data
- Keep only if you plan to retrain from scratch

---

### 3. **embeddings_CommonVoice/** (~100-500 MB)
**Purpose:** Intermediate embeddings from training iterations  
**Safe to delete:** ✅ YES - Training complete  
**Space saved:** ~100-500 MB

```
embeddings_CommonVoice/
├── embeddings_iter_1.npy
├── embeddings_iter_2.npy
├── embeddings_iter_3.npy
├── pseudo_labels_iter_1.npy
├── pseudo_labels_iter_2.npy
└── pseudo_labels_iter_3.npy
```

**Why safe:**
- Intermediate results saved during training
- Final model captures all learned information
- Only needed if analyzing training progression

---

### 4. **embeddings_IEMOCAP/** (~50-200 MB)
**Purpose:** Intermediate embeddings from IEMOCAP training  
**Safe to delete:** ✅ YES if not using IEMOCAP model  
**Space saved:** ~50-200 MB

---

### 5. **Intermediate Model Checkpoints** (~50-100 MB each)
**Purpose:** Training snapshots  
**Safe to delete:** ⚠️ PARTIALLY - Keep final versions only

```
models_CommonVoice/
├── encoder_initial.pt          # ❌ Can delete (initial state)
├── encoder_iter_1.pt           # ❌ Can delete (intermediate)
├── encoder_iter_2.pt           # ❌ Can delete (intermediate)
├── encoder_epoch_10.pt         # ❌ Can delete (training checkpoint)
├── encoder_final.pt            # ✅ KEEP (final model)
└── classifier_best.pt          # ✅ KEEP (best classifier)
```

**Keep only:** `encoder_final.pt` + `classifier_best.pt`  
**Space saved:** ~150-300 MB

---

### 6. **Python Cache Files** (~1-10 MB)
**Purpose:** Compiled Python bytecode  
**Safe to delete:** ✅ YES - Regenerated automatically

```
src/__pycache__/                # Python cache
*.pyc                           # Compiled Python files
```

---

### 7. **Backup/Temporary Scripts** 
**Purpose:** Old/backup versions  
**Safe to delete:** ✅ YES if you have the main version

```
src/self_supervised_training_backup.py    # ❌ Can delete
src/self_supervised_training_macos.py     # ⚠️ Keep if on macOS
src/self_supervised_training_CommonDB     # ❌ Can delete if duplicate
```

**Keep:** Main training script only (`self_supervised_training.py`)

---

### 8. **Utility Scripts (Optional)** (~minimal space)
**Safe to delete:** ⚠️ Optional - Keep for convenience

```
check_environment.py            # ⚠️ Keep for setup verification
organize_librispeech.py         # ❌ Delete if not using LibriSpeech
verify_gpu.py                   # ⚠️ Keep for troubleshooting
```

---

## 🚫 DO NOT DELETE (Essential Files)

### Models & Results
```
models_CommonVoice/
├── encoder_final.pt                    # ✅ KEEP - Final encoder
├── classifier_best.pt                  # ✅ KEEP - Best classifier
├── EVALUATION_REPORT.md                # ✅ KEEP - Performance metrics
├── evaluation_results.json             # ✅ KEEP - Metrics JSON
├── classification_report.txt           # ✅ KEEP - Detailed report
├── confusion_matrix_test.png           # ✅ KEEP - Visualization
├── confusion_matrix_training.png       # ✅ KEEP - Visualization
└── CommonVoice_training_analysis.png   # ✅ KEEP - Training curves
```

### Documentation
```
README.md                       # ✅ KEEP - Project overview
model_card.md                   # ✅ KEEP - Model documentation
model_config.yaml               # ✅ KEEP - Configuration
INFERENCE_GUIDE.md              # ✅ KEEP - Usage instructions
PROJECT_STRUCTURE.md            # ✅ KEEP - File organization
SAFE_TO_DELETE.md               # ✅ KEEP - This file!
```

### Source Code
```
src/
├── self_supervised_training.py         # ✅ KEEP - Main training
├── evaluate_model.py                   # ✅ KEEP - Evaluation
├── feature_extraction.py               # ✅ KEEP - Feature extraction
├── audio_preprocessing.py              # ✅ KEEP - Audio processing
└── visualize_training.py               # ✅ KEEP - Visualization
```

### Dependencies
```
requirements.txt                # ✅ KEEP - For inference
requirements_gpu.txt            # ⚠️ Optional - For training only
requirements_training.txt       # ⚠️ Optional - For training only
```

---

## 📊 Space Savings Summary

| Item | Estimated Size | Safe to Delete? | Priority |
|------|---------------|-----------------|----------|
| `audio_data/` | 5-20 GB | ✅ YES | 🔴 HIGH |
| `database/` | 10-50 GB | ✅ YES | 🔴 HIGH |
| `embeddings_*/` | 100-700 MB | ✅ YES | 🟡 MEDIUM |
| Intermediate models | 150-300 MB | ⚠️ PARTIAL | 🟡 MEDIUM |
| `__pycache__/` | 1-10 MB | ✅ YES | 🟢 LOW |
| Backup scripts | ~1 MB | ✅ YES | 🟢 LOW |

**Total potential savings:** ~15-70 GB (depending on dataset sizes)

---

## 🔧 Deletion Commands

### Safe Deletion (Terminal)

```bash
# Navigate to project root
cd "/Users/ronalghosh/Documents/FIEM/Minor Project/DED-main"

# Delete large data folders
rm -rf audio_data/
rm -rf database/
rm -rf embeddings_CommonVoice/
rm -rf embeddings_IEMOCAP/

# Delete intermediate model checkpoints
cd models_CommonVoice/
rm encoder_initial.pt encoder_iter_1.pt encoder_iter_2.pt encoder_epoch_10.pt

# Delete Python cache
cd ..
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f -name "*.pyc" -delete

# Delete backup scripts (optional)
cd src/
rm self_supervised_training_backup.py
rm self_supervised_training_CommonDB

echo "✅ Cleanup complete!"
```

### Conservative Approach (Move to Archive)

If you're nervous about permanent deletion:

```bash
# Create archive folder
mkdir -p ../DED-archive

# Move instead of delete
mv audio_data/ ../DED-archive/
mv database/ ../DED-archive/
mv embeddings_*/ ../DED-archive/

echo "✅ Files moved to ../DED-archive"
echo "Delete archive folder after confirming everything works"
```

---

## ✅ Post-Deletion Checklist

After deleting files, verify your model still works:

1. **Check model files exist:**
   ```bash
   ls models_CommonVoice/encoder_final.pt
   ls models_CommonVoice/classifier_best.pt
   ```

2. **Test inference:**
   ```python
   # Run a quick inference test (see INFERENCE_GUIDE.md)
   ```

3. **Verify documentation:**
   ```bash
   ls model_card.md model_config.yaml INFERENCE_GUIDE.md
   ```

4. **Check disk space:**
   ```bash
   du -sh .  # See current folder size
   ```

---

## 📦 What to Keep for Publication/Demo

### Minimal Package (~200-500 MB)
```
DED-main/
├── models_CommonVoice/
│   ├── encoder_final.pt                ✅
│   ├── classifier_best.pt              ✅
│   ├── EVALUATION_REPORT.md            ✅
│   ├── evaluation_results.json         ✅
│   └── *.png (visualizations)          ✅
├── src/
│   └── (essential scripts)             ✅
├── model_card.md                       ✅
├── model_config.yaml                   ✅
├── INFERENCE_GUIDE.md                  ✅
├── PROJECT_STRUCTURE.md                ✅
├── README.md                           ✅
└── requirements.txt                    ✅
```

This contains everything needed to:
- ✅ Load and use the model
- ✅ Understand the architecture
- ✅ Reproduce results
- ✅ Publish in papers
- ✅ Demo to others

---

## 🔄 If You Need to Restore

### Regenerate Features
If you kept original datasets but deleted features:
```bash
cd src
python feature_extraction.py --dataset CommonVoice
```

### Retrain Model
If you deleted intermediate checkpoints but kept final model:
- **Not needed** - Final model is sufficient for inference
- Only retrain if you want to modify architecture

---

## 💡 Final Recommendations

### For Publication/Archival:
1. ✅ Keep final models + evaluation reports
2. ✅ Keep all documentation (MD, YAML files)
3. ✅ Keep visualizations (PNG files)
4. ✅ Keep source code
5. ❌ Delete datasets, features, embeddings, intermediate checkpoints

### For Active Development:
1. ✅ Keep everything initially
2. ⚠️ Delete audio_data/ only after confirming training is complete
3. ⚠️ Keep intermediate checkpoints until final evaluation

### For Long-term Storage:
1. ✅ Compress with: `tar -czf DED-minimal.tar.gz models_CommonVoice/ src/ *.md *.yaml requirements.txt`
2. ✅ Estimated archive size: ~100-200 MB
3. ✅ Contains everything needed for future use

---

*Last updated: December 25, 2025*

**Questions?** Refer to `model_card.md` for model details or `INFERENCE_GUIDE.md` for usage.
