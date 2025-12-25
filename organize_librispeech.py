#!/usr/bin/env python3
"""
LibriSpeech Audio Organization Script
Collects all audio files from nested subfolders into one clean directory
"""

import shutil
from pathlib import Path
from tqdm import tqdm

def organize_librispeech_files(source_dir: str, output_dir: str):
    """
    Copy all audio files from nested LibriSpeech subfolders into one clean directory.
    
    Args:
        source_dir: Path to LibriSpeech/train-clean-100 directory
        output_dir: Path to output directory for organized files
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Validate source directory
    if not source_path.exists():
        print(f"❌ Error: Source directory '{source_dir}' does not exist!")
        return
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}")
    print(f"📁 LibriSpeech Audio Organization")
    print(f"{'='*70}")
    print(f"Source: {source_path.absolute()}")
    print(f"Output: {output_path.absolute()}")
    
    # Find all audio files (FLAC format for LibriSpeech)
    print(f"\n🔍 Scanning for audio files...")
    audio_files = list(source_path.rglob("*.flac"))
    
    if not audio_files:
        print(f"⚠️  No audio files found in '{source_dir}'")
        return
    
    print(f"✅ Found {len(audio_files)} audio files")
    print(f"\n📋 Copying files to clean directory...")
    
    # Copy all files to output directory with progress bar
    copied_count = 0
    skipped_count = 0
    error_count = 0
    
    for audio_file in tqdm(audio_files, desc="🎵 Organizing", unit="file"):
        try:
            # Use original filename (already unique in LibriSpeech format: speaker-chapter-utterance.flac)
            output_file = output_path / audio_file.name
            
            # Skip if file already exists
            if output_file.exists():
                skipped_count += 1
                continue
            
            # Copy file
            shutil.copy2(audio_file, output_file)
            copied_count += 1
            
        except Exception as e:
            error_count += 1
            print(f"\n⚠️  Error copying {audio_file.name}: {str(e)}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"✅ Organization Complete!")
    print(f"{'='*70}")
    print(f"Total files found:    {len(audio_files)}")
    print(f"Successfully copied:  {copied_count}")
    if skipped_count > 0:
        print(f"Skipped (existing):   {skipped_count}")
    if error_count > 0:
        print(f"Errors:               {error_count}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Configuration
    SOURCE_DIR = "./database/LibriSpeech/train-clean-100"
    OUTPUT_DIR = "./database/librispeech_organized"
    
    print("\n" + "="*70)
    print("🎙️  LibriSpeech Dataset Organization Tool")
    print("="*70)
    print("This script will collect all audio files from nested subfolders")
    print("and organize them into one clean directory for easy processing.")
    print("="*70)
    
    # Run organization
    organize_librispeech_files(SOURCE_DIR, OUTPUT_DIR)
    
    print("🎉 Done! All audio files are now in one clean directory.")
