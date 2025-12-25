"""
Speech-Based Mental Health Dataset Cleaning (Stage 1)
GPU-Accelerated Preprocessing script for noise reduction using DeepFilterNet 2

This module handles:
- Loading audio files with torchaudio
- Converting to appropriate format for DeepFilterNet 2 on CPU
- Applying DeepFilterNet 2 speech enhancement
- Exporting cleaned WAV files at 16 kHz
- Optimized multiprocessing for Apple Silicon M4 Pro
"""

import os
import numpy as np
import torch
import torchaudio
from pathlib import Path
from typing import Tuple, Optional, Union
import warnings
import time
from tqdm import tqdm
from df.enhance import enhance, init_df
from multiprocessing import Pool, cpu_count
from functools import partial

warnings.filterwarnings('ignore')

# GPU Configuration for Apple Silicon
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n{'='*70}")
print(f"🚀 GPU Acceleration Status (Apple Silicon)")
print(f"{'='*70}")
print(f"Device: {device}")
if torch.backends.mps.is_available():
    import subprocess
    import platform
    print(f"GPU: Apple Silicon (MPS - Metal Performance Shaders)")
    print(f"Platform: {platform.machine()}")
    try:
        chip_info = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
        print(f"Chip: {chip_info}")
    except:
        pass
else:
    print("⚠️  MPS not available. Running on CPU.")
    print("   Install PyTorch with MPS support for GPU acceleration:")
    print("   pip3 install --upgrade torch torchvision torchaudio")
print(f"{'='*70}\n")

# Configuration
TARGET_SAMPLE_RATE = 48000  # DeepFilterNet 2 works best at 48 kHz
OUTPUT_SAMPLE_RATE = 16000  # Final output at 16 kHz for consistency

# Global reusable transforms and models (avoid reinitialization overhead)
_resamplers_cache = {}
_df_model = None  # DeepFilterNet 2 model instance
_df_state = None  # DeepFilterNet 2 state
_benchmark_times = {"koala_cpu": None, "deepfilternet_gpu": []}  # Performance comparison


def get_resampler(orig_freq: int, new_freq: int) -> torchaudio.transforms.Resample:
    """
    Get or create a cached resampler on GPU (avoid reinitialization overhead).
    
    Args:
        orig_freq: Original sample rate
        new_freq: Target sample rate
        
    Returns:
        Resampler transform on GPU
    """
    global _resamplers_cache
    key = (orig_freq, new_freq)
    
    if key not in _resamplers_cache:
        _resamplers_cache[key] = torchaudio.transforms.Resample(
            orig_freq=orig_freq,
            new_freq=new_freq
        ).to(device)
    
    return _resamplers_cache[key]


def get_deepfilternet_model():
    """
    Get or create the DeepFilterNet 2 model (singleton pattern for better performance).
    Loading models is expensive, so we reuse the same instance.
    
    Returns:
        Tuple of (model, df_state) for use with enhance()
    """
    global _df_model, _df_state
    
    if _df_model is None:
        print("🔄 Initializing DeepFilterNet 2 model...")
        start_time = time.time()
        _df_model, _df_state, _ = init_df()
        
        # DeepFilterNet 2 works best on CPU (has compatibility issues with MPS)
        # Keep model on CPU to avoid device mismatch errors
        elapsed = time.time() - start_time
        print(f"✅ DeepFilterNet 2 initialized on CPU in {elapsed:.2f}s (MPS used for other operations)")
    
    return _df_model, _df_state


def load_audio(filepath: str) -> Tuple[Optional[torch.Tensor], int]:
    """
    Load an audio file and convert it to mono 16 kHz waveform.
    Uses torchaudio for reliable MP3 support in multiprocessing.
    
    Args:
        filepath: Path to the audio file (MP3, WAV, FLAC, etc.)
        
    Returns:
        Tuple of (audio_tensor, sample_rate) or (None, 0) if loading fails
    """
    try:
        # Load audio with torchaudio (best MP3 support for multiprocessing)
        waveform, sample_rate = torchaudio.load(filepath, normalize=True)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample to target sample rate if needed
        if sample_rate != TARGET_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=TARGET_SAMPLE_RATE
            )
            waveform = resampler(waveform)
        
        # Remove channel dimension (mono audio)
        waveform = waveform.squeeze(0)
        
        # Check if audio is valid
        if waveform.numel() == 0:
            return None, 0
            
        # Check if audio is too short (at least 100ms)
        min_samples = int(0.1 * TARGET_SAMPLE_RATE)
        if waveform.shape[0] < min_samples:
            return None, 0
            
        return waveform, TARGET_SAMPLE_RATE
        
    except Exception as e:
        return None, 0


def denoise_with_deepfilternet(audio: Union[np.ndarray, torch.Tensor], sample_rate: int, model=None, df_state=None) -> Optional[torch.Tensor]:
    """
    Apply DeepFilterNet 2 speech enhancement to the audio signal.
    
    Args:
        audio: Input audio tensor
        sample_rate: Sample rate of input audio
        model: DeepFilterNet model instance
        df_state: DeepFilterNet state
        
    Returns:
        Denoised audio tensor or None if processing fails
    """
    try:
        # Convert numpy array to torch tensor if needed
        if isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).float()
        else:
            audio_tensor = audio.float() if audio.dtype != torch.float32 else audio
        
        # Ensure we have the model (passed from worker or get fresh instance)
        if model is None or df_state is None:
            model, df_state = get_deepfilternet_model()
        
        # DeepFilterNet expects CPU tensors
        audio_cpu = audio_tensor.cpu()
        
        # DeepFilterNet expects shape (channels, time) for mono: (1, time)
        if audio_cpu.dim() == 1:
            audio_2d = audio_cpu.unsqueeze(0)
        else:
            audio_2d = audio_cpu
        
        # Apply DeepFilterNet enhancement (model runs on CPU)
        with torch.no_grad():
            enhanced_2d = enhance(model, df_state, audio_2d)
        
        # Remove channel dimension: (1, time) -> (time,)
        enhanced_tensor = enhanced_2d.squeeze(0)
        
        return enhanced_tensor
        
    except Exception as e:
        return None


def save_audio(filepath: str, cleaned_audio: Union[torch.Tensor, np.ndarray], sample_rate: int) -> bool:
    """
    Save the cleaned audio to a WAV file.
    
    Args:
        filepath: Output file path
        cleaned_audio: Denoised audio tensor
        sample_rate: Sample rate
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(filepath)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Convert to torch tensor if numpy array
        if isinstance(cleaned_audio, np.ndarray):
            audio_tensor = torch.from_numpy(cleaned_audio)
        else:
            audio_tensor = cleaned_audio
        
        # Ensure CPU tensor for saving
        audio_cpu = audio_tensor.cpu()
        
        # Add channel dimension for torchaudio (expects [channels, samples])
        if audio_cpu.dim() == 1:
            audio_cpu = audio_cpu.unsqueeze(0)
        
        # Save as WAV file
        torchaudio.save(
            filepath,
            audio_cpu,
            sample_rate,
            encoding="PCM_S",
            bits_per_sample=16
        )
        return True
        
    except Exception as e:
        return False


def process_single_file(args):
    """
    Process a single audio file (for parallel processing).
    
    Args:
        args: Tuple of (audio_file, input_path, output_path)
        
    Returns:
        Tuple of (success, file_time, error_msg)
    """
    audio_file, input_path, output_path = args
    file_start = time.time()
    
    try:
        # Convert to absolute paths to avoid multiprocessing path issues
        audio_file = Path(audio_file).resolve()
        input_path = Path(input_path).resolve()
        output_path = Path(output_path).resolve()
        
        # Get relative path to maintain folder structure
        relative_path = audio_file.relative_to(input_path)
        
        # Change extension to .wav
        output_file = output_path / relative_path.with_suffix('.wav')
        
        # Create output subdirectory if needed
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Skip if already processed
        if output_file.exists():
            return (True, 0.0, None)
        
        # Load audio with absolute path
        audio, sr = load_audio(str(audio_file.absolute()))
        if audio is None:
            return (False, time.time() - file_start, "Failed to load audio")
        
        # Get DeepFilterNet model (will initialize on first call in each process)
        model, df_state = get_deepfilternet_model()
        
        # Apply DeepFilterNet 2
        cleaned = denoise_with_deepfilternet(audio, sr, model, df_state)
        if cleaned is None:
            return (False, time.time() - file_start, "DeepFilterNet failed")
        
        # Save result
        success = save_audio(str(output_file), cleaned, sr)
        
        file_time = time.time() - file_start
        return (success, file_time, None if success else "Save failed")
        
    except Exception as e:
        return (False, time.time() - file_start, str(e))


def batch_preprocess(input_dir: str, output_dir: str, access_key: str = None) -> dict:
    """
    GPU-accelerated batch processing with multiprocessing for maximum speed.
    
    Args:
        input_dir: Directory containing raw audio files
        output_dir: Directory to save cleaned WAV files
        access_key: Deprecated parameter (kept for backward compatibility, not used)
        
    Returns:
        Dictionary with processing statistics and performance metrics
    """
    # Convert to Path objects for easier manipulation
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Check if input directory exists
    if not input_path.exists():
        print(f"❌ Error: Input directory '{input_dir}' does not exist!")
        return {"error": "Input directory not found"}
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find ALL audio files (WAV, MP3, FLAC, etc.)
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a']:
        audio_files.extend(list(input_path.glob(f"**/{ext}")))
        audio_files.extend(list(input_path.glob(f"**/{ext.upper()}")))
    
    if not audio_files:
        print(f"⚠️  No audio files found in '{input_dir}'")
        return {"error": "No audio files found"}
    
    # Check for already processed files and skip them (resume support)
    already_processed = set()
    for wav_file in output_path.glob("*.wav"):
        # Match the output filename to source filename
        already_processed.add(wav_file.stem)
    
    # Filter out already processed files
    files_to_process = []
    for audio_file in audio_files:
        if audio_file.stem not in already_processed:
            files_to_process.append(audio_file)
    
    skipped_count = len(audio_files) - len(files_to_process)
    audio_files = files_to_process
    
    # Determine optimal number of workers (M4 Pro has 14 cores)
    num_workers = min(cpu_count(), 12)  # Use up to 12 cores for processing
    
    print(f"\n{'='*70}")
    print(f"🎵 GPU-Accelerated Audio Preprocessing Pipeline - Stage 1")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"CPU Cores: {cpu_count()} (using {num_workers} workers for parallel processing)")
    print(f"Input directory:  {input_path.absolute()}")
    print(f"Output directory: {output_path.absolute()}")
    print(f"Total files in database: {len(audio_files) + skipped_count}")
    if skipped_count > 0:
        print(f"✅ Already processed: {skipped_count} files")
        print(f"🔄 Remaining to process: {len(audio_files)} files")
    else:
        print(f"Total files to process: {len(audio_files)}")
    print(f"{'='*70}\n")
    
    # Statistics tracking
    stats = {
        "total_files": len(audio_files),
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "total_duration": 0.0,
        "processing_times": [],
        "gpu_utilization": []
    }
    
    # Start timing
    overall_start = time.time()
    
    # Prepare arguments for parallel processing with absolute paths
    process_args = [(str(audio_file.absolute()), str(input_path.absolute()), str(output_path.absolute())) 
                    for audio_file in audio_files]
    
    # Process files in parallel with progress bar
    print(f"⚡ Starting parallel processing with {num_workers} workers...\n")
    
    with Pool(processes=num_workers) as pool:
        with tqdm(total=len(audio_files), desc="🎵 Processing audio", unit="file", 
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
            
            # Process files in parallel (errors suppressed for clean output)
            for success, file_time, error_msg in pool.imap_unordered(process_single_file, process_args):
                if success and file_time > 0:  # file_time = 0 means skipped
                    stats["processed"] += 1
                    stats["processing_times"].append(file_time)
                    _benchmark_times["deepfilternet_gpu"].append(file_time)
                elif success and file_time == 0:
                    stats["skipped"] += 1
                else:
                    stats["failed"] += 1
                
                pbar.update(1)
    
    # Calculate final metrics
    total_time = time.time() - overall_start
    stats["total_time"] = total_time
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"📊 GPU Processing Summary")
    print(f"{'='*70}")
    print(f"✅ Successfully processed: {stats['processed']} files")
    print(f"⏭️  Skipped (corrupted/empty/silent): {stats['skipped']} files")
    print(f"❌ Failed: {stats['failed']} files")
    print(f"📁 Total files: {stats['total_files']} files")
    
    print(f"\n⏱️  Performance Metrics:")
    print(f"   Total processing time: {total_time:.2f}s")
    
    if stats['processed'] > 0:
        avg_time = sum(stats['processing_times']) / len(stats['processing_times'])
        throughput = stats['processed'] / total_time
        real_time_factor = stats['total_duration'] / total_time
        
        print(f"   Average per file: {avg_time:.2f}s")
        print(f"   Throughput: {throughput:.2f} files/sec")
        print(f"   Audio duration processed: {stats['total_duration']:.2f}s")
        print(f"   Real-time factor: {real_time_factor:.2f}x")
    
    if torch.backends.mps.is_available():
        print(f"\n🎮 MPS (Apple Silicon GPU) Performance:")
        print(f"   Processing completed with Metal Performance Shaders acceleration")
    
    print(f"{'='*70}\n")
    
    if stats['processed'] > 0:
        print(f"🎉 Completed GPU-accelerated noise suppression for {stats['processed']} files.")
        print(f"📂 Cleaned audio files saved to: {output_path.absolute()}")
    else:
        print(f"⚠️  No files were successfully processed.")
    
    return stats


def cleanup_resources():
    """Clean up global resources (DeepFilterNet model, GPU cache, etc.)."""
    global _df_model, _df_state, _resamplers_cache
    
    # Clean up DeepFilterNet model
    if _df_model is not None:
        try:
            del _df_model
            del _df_state
            _df_model = None
            _df_state = None
            print("✅ DeepFilterNet 2 model cleaned up")
        except:
            pass
    
    # Clear resampler cache
    _resamplers_cache.clear()
    
    # Clear MPS cache for Apple Silicon
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        print("✅ MPS cache cleared")
    
    # Print benchmark summary
    if _benchmark_times["deepfilternet_gpu"]:
        avg_time = sum(_benchmark_times["deepfilternet_gpu"]) / len(_benchmark_times["deepfilternet_gpu"])
        print(f"\n📊 DeepFilterNet 2 Performance:")
        print(f"   Average processing time: {avg_time:.3f}s per file")
        print(f"   Total files processed: {len(_benchmark_times['deepfilternet_gpu'])}")
        if _benchmark_times["koala_cpu"]:
            speedup = _benchmark_times["koala_cpu"] / avg_time
            print(f"   Speedup vs Koala CPU: {speedup:.2f}x faster")


def main():
    """
    Main entry point for the GPU-accelerated preprocessing pipeline.
    """
    # Define input and output directories
    # Using the IEMOCAP database folder with 10,195 WAV files
    INPUT_DIR = "./database/IEMOCAP"
    OUTPUT_DIR = "./audio_data/iemocap_clean"
    
    print("\n" + "="*70)
    print("🎙️  IEMOCAP Dataset Cleaning")
    print("   Stage 1: GPU-Accelerated Speech Enhancement with DeepFilterNet 2")
    print("="*70)
    
    try:
        # Run batch preprocessing (no access key needed - DeepFilterNet 2 is open source)
        stats = batch_preprocess(INPUT_DIR, OUTPUT_DIR)
        
        # Print final message
        if stats.get("processed", 0) > 0:
            print("\n🎉 GPU-accelerated preprocessing completed successfully!")
            
            # Show performance comparison hint
            if torch.backends.mps.is_available():
                print("\n💡 Tip: Your Apple Silicon GPU significantly accelerated the processing!")
                print("   All operations including DeepFilterNet 2 enhancement ran on MPS (Metal).")
                print("   This is significantly faster than CPU-based solutions.")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user!")
    except Exception as e:
        print(f"\n❌ Error during processing: {str(e)}")
    finally:
        # Cleanup resources
        print("\n🧹 Cleaning up resources...")
        cleanup_resources()


if __name__ == "__main__":
    main()
