#!/bin/bash
# Space Cleanup Script for DED-main Project
# Run this to delete large data files and free up 15-70 GB

echo "🧹 Starting DED-main Space Cleanup..."
echo "================================================"

# Navigate to project root
cd "/Users/ronalghosh/Documents/FIEM/Minor Project/DED-main" || exit

# Show current size
echo "📊 Current project size:"
du -sh .

echo ""
echo "⚠️  WARNING: This will delete the following folders:"
echo "  - audio_data/ (5-20 GB)"
echo "  - database/ (10-50 GB)"
echo "  - embeddings_CommonVoice/ (100-500 MB)"
echo "  - embeddings_IEMOCAP/ (50-200 MB)"
echo "  - Intermediate model checkpoints (150-300 MB)"
echo ""
read -p "Continue? (yes/no): " confirm

if [ "$confirm" != "yes" ]; then
    echo "❌ Cleanup cancelled"
    exit 0
fi

echo ""
echo "🗑️  Deleting large data folders..."

# Delete audio data
if [ -d "audio_data" ]; then
    echo "  Deleting audio_data/..."
    rm -rf audio_data/
    echo "  ✅ audio_data/ deleted"
fi

# Delete database
if [ -d "database" ]; then
    echo "  Deleting database/..."
    rm -rf database/
    echo "  ✅ database/ deleted"
fi

# Delete embeddings
if [ -d "embeddings_CommonVoice" ]; then
    echo "  Deleting embeddings_CommonVoice/..."
    rm -rf embeddings_CommonVoice/
    echo "  ✅ embeddings_CommonVoice/ deleted"
fi

if [ -d "embeddings_IEMOCAP" ]; then
    echo "  Deleting embeddings_IEMOCAP/..."
    rm -rf embeddings_IEMOCAP/
    echo "  ✅ embeddings_IEMOCAP/ deleted"
fi

# Delete intermediate models
echo ""
echo "🗑️  Deleting intermediate model checkpoints..."
cd models_CommonVoice/ 2>/dev/null

if [ -f "encoder_initial.pt" ]; then
    rm encoder_initial.pt
    echo "  ✅ encoder_initial.pt deleted"
fi

if [ -f "encoder_iter_1.pt" ]; then
    rm encoder_iter_1.pt
    echo "  ✅ encoder_iter_1.pt deleted"
fi

if [ -f "encoder_iter_2.pt" ]; then
    rm encoder_iter_2.pt
    echo "  ✅ encoder_iter_2.pt deleted"
fi

if [ -f "encoder_epoch_10.pt" ]; then
    rm encoder_epoch_10.pt
    echo "  ✅ encoder_epoch_10.pt deleted"
fi

cd ..

# Delete Python cache
echo ""
echo "🗑️  Deleting Python cache files..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -type f -name "*.pyc" -delete 2>/dev/null
echo "  ✅ __pycache__/ deleted"

# Delete backup scripts (optional)
echo ""
echo "🗑️  Deleting backup scripts..."
cd src/ 2>/dev/null

if [ -f "self_supervised_training_backup.py" ]; then
    rm self_supervised_training_backup.py
    echo "  ✅ self_supervised_training_backup.py deleted"
fi

if [ -f "self_supervised_training_CommonDB" ]; then
    rm self_supervised_training_CommonDB
    echo "  ✅ self_supervised_training_CommonDB deleted"
fi

cd ..

echo ""
echo "================================================"
echo "✅ Cleanup Complete!"
echo ""
echo "📊 New project size:"
du -sh .

echo ""
echo "✨ Essential files preserved:"
echo "  - models_CommonVoice/encoder_final.pt"
echo "  - models_CommonVoice/classifier_best.pt"
echo "  - All documentation (*.md files)"
echo "  - Source code (src/)"
echo "  - Evaluation reports and visualizations"
echo ""
echo "📚 See SAFE_TO_DELETE.md for details"
echo "🚀 See INFERENCE_GUIDE.md to use the model"
echo ""
