"""
GPU-Accelerated Feature Extraction Pipeline
Extracts embeddings from audio files using Wav2Vec2-large-xlsr-53 on Apple Silicon MPS
Optimized for MacBook Pro M4 Pro with multiprocessing
"""

import os
import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List
from tqdm import tqdm
import time
import warnings
from transformers import Wav2Vec2FeatureExtractor as HFWav2Vec2FeatureExtractor, Wav2Vec2Model
from multiprocessing import Pool, cpu_count
from functools import partial

warnings.filterwarnings('ignore')

# ============================================================================
# GPU Configuration for Apple Silicon
# ============================================================================

def check_gpu():
    """Use CPU for maximum stability and memory efficiency."""
    device = torch.device('cpu')
    
    import subprocess
    import platform
    
    print("\n" + "="*70)
    print("⚙️  Optimized CPU Processing (Maximum Stability)")
    print("="*70)
    print(f"Device: CPU")
    print(f"Platform: {platform.machine()}")
    try:
        chip_info = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
        print(f"Chip: {chip_info}")
    except:
        pass
    print(f"Strategy: Low memory footprint, stable processing")
    print("="*70 + "\n")
    
    return device

def print_cpu_stats(prefix=""):
    """Print CPU device status."""
    print(f"{prefix}[Device: CPU (Stable Processing)]")

# ============================================================================
# Audio Loading and Preprocessing
# ============================================================================

def load_audio_file(file_path: str, target_sr: int = 16000, device: str = 'cpu') -> Optional[torch.Tensor]:
    """
    Load audio file (WAV or MP3) and convert to mono 16kHz waveform.
    
    Args:
        file_path: Path to audio file
        target_sr: Target sample rate (16000 for Wav2Vec2)
        device: Target device (kept on CPU for stability)
        
    Returns:
        Audio tensor on CPU or None if loading fails
    """
    try:
        # Load audio using torchaudio
        waveform, sample_rate = torchaudio.load(file_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample if necessary (on CPU for compatibility)
        if sample_rate != target_sr:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=target_sr
            )
            waveform = resampler(waveform)
        
        # Squeeze to 1D and keep on CPU
        waveform = waveform.squeeze(0)
        
        return waveform
        
    except Exception as e:
        return None

# ============================================================================
# Wav2Vec2 Model Setup
# ============================================================================

class Wav2Vec2FeatureExtractor:
    """MPS-accelerated feature extraction using Wav2Vec2-large-xlsr-53."""
    
    def __init__(self, device: torch.device):
        """
        Initialize Wav2Vec2 model and processor on MPS.
        
        Args:
            device: PyTorch device (mps or cpu)
        """
        self.device = device
        self.model_name = "facebook/wav2vec2-large-xlsr-53"
        
        print("🔄 Loading Wav2Vec2-large-xlsr-53 model...")
        start_time = time.time()
        
        # Load feature extractor (for audio preprocessing) - use cached files
        self.feature_extractor = HFWav2Vec2FeatureExtractor.from_pretrained(
            self.model_name,
            local_files_only=True
        )
        
        # Load model on CPU with standard precision for maximum stability
        self.model = Wav2Vec2Model.from_pretrained(
            self.model_name,
            use_safetensors=True,
            local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        elapsed = time.time() - start_time
        print(f"✅ Model loaded on {self.device} in {elapsed:.2f}s")
        print_cpu_stats("   ")
        
    def extract_features(self, waveform: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Extract feature embeddings from audio waveform.
        
        Args:
            waveform: Audio tensor (1D, on CPU)
            
        Returns:
            Feature embeddings (last_hidden_state) or None if extraction fails
        """
        try:
            # Process audio through feature extractor
            waveform_cpu = waveform.cpu().numpy() if waveform.is_cuda or waveform.device.type == 'mps' else waveform.numpy()
            
            inputs = self.feature_extractor(
                waveform_cpu,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True
            )
            
            # Keep on CPU for stability
            input_values = inputs.input_values
            
            # Extract features with minimal memory footprint
            with torch.inference_mode():
                outputs = self.model(input_values)
                
            # Get features and immediately convert to numpy to free memory
            features = outputs.last_hidden_state.squeeze(0).numpy()
            
            # Force garbage collection
            del outputs, input_values
            import gc
            gc.collect()
            
            return torch.from_numpy(features)
            return features
            
        except Exception as e:
            return None
    
    def cleanup(self):
        """Clean up device memory aggressively."""
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'feature_extractor'):
            del self.feature_extractor
        import gc
        gc.collect()
        gc.collect()  # Double collection for thoroughness

# ============================================================================
# Single File Processing (for multiprocessing - MODEL LOADED ONCE PER WORKER)
# ============================================================================

# Global model instance for each worker process
_worker_extractor = None

def init_worker(device_str):
    """
    Initialize worker process with a SINGLE model instance.
    This is called ONCE per worker at startup.
    """
    global _worker_extractor
    device = torch.device(device_str)
    _worker_extractor = Wav2Vec2FeatureExtractor(device)

# ============================================================================
# Single File Processing (using pre-loaded model)
# ============================================================================

def process_single_file(args):
    """
    Process a single audio file using PRE-LOADED model.
    Model is loaded ONCE per worker, not per file.
    
    Args:
        args: Tuple of (audio_file, input_path, output_path)
        
    Returns:
        Tuple of (success, processing_time, feature_shape, error_msg)
    """
    global _worker_extractor
    audio_file, input_path, output_path = args
    file_start = time.time()
    
    try:
        # Get paths
        relative_path = audio_file.relative_to(input_path)
        output_file = output_path / relative_path.with_suffix('.npy')
        
        # Skip if already processed
        if output_file.exists():
            return (True, time.time() - file_start, None, "skipped")
        
        # Load audio file
        waveform = load_audio_file(str(audio_file), device='cpu')
        if waveform is None:
            return (False, time.time() - file_start, None, "load_failed")
        
        # Check for silence
        if torch.max(torch.abs(waveform)).item() < 0.001:
            return (True, time.time() - file_start, None, "silent")
        
        # Extract features using pre-loaded model
        features = _worker_extractor.extract_features(waveform)
        if features is None:
            return (False, time.time() - file_start, None, "extraction_failed")
        
        # Save features
        output_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_file), features.numpy())
        
        # Return success
        feature_shape = features.shape
        return (True, time.time() - file_start, feature_shape, None)
        
    except Exception as e:
        return (False, time.time() - file_start, None, str(e))

# ============================================================================
# Batch Processing Pipeline with Multiprocessing
# ============================================================================

def batch_extract_features(
    input_dir: str,
    output_dir: str,
    device: torch.device,
    file_extensions: List[str] = ['.wav', '.mp3'],
    num_workers: int = None
) -> dict:
    """
    Batch process audio files and extract Wav2Vec2 features with multiprocessing.
    
    Args:
        input_dir: Directory containing audio files
        output_dir: Directory to save feature embeddings
        device: PyTorch device (mps or cpu)
        file_extensions: List of supported audio file extensions
        num_workers: Number of parallel workers (default: cpu_count())
        
    Returns:
        Dictionary with processing statistics
    """
    # Convert to Path objects
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Check if input directory exists
    if not input_path.exists():
        print(f"❌ Error: Input directory '{input_dir}' does not exist!")
        return {"error": "Input directory not found"}
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all audio files
    audio_files = []
    for ext in file_extensions:
        audio_files.extend(list(input_path.glob(f"*{ext}")))
    
    if not audio_files:
        print(f"❌ No audio files found in {input_dir}")
        return {"error": "No audio files found"}
    
    # Set number of workers - use only 2 for maximum stability and low memory usage
    if num_workers is None:
        num_workers = 2  # Minimal workers to prevent system crashes
    
    print("\n" + "="*70)
    print("🎵 CPU-Optimized Feature Extraction Pipeline (Stable)")
    print("="*70)
    print(f"Model: facebook/wav2vec2-large-xlsr-53")
    print(f"Device: {device}")
    print(f"Workers: {num_workers} (low memory footprint)")
    print(f"Input directory:  {input_path}")
    print(f"Output directory: {output_path}")
    print(f"Total files found: {len(audio_files)}")
    print(f"Strategy: Stability-first, prevents crashes, aggressive cleanup")
    print("="*70 + "\n")
    
    # Statistics tracking
    stats = {
        "total_files": len(audio_files),
        "processed": 0,
        "failed": 0,
        "skipped": 0,
        "processing_times": [],
        "feature_shapes": []
    }
    
    # Start timing
    overall_start = time.time()
    
    # Prepare arguments for multiprocessing (without device, it's in initializer)
    process_args = [(f, input_path, output_path) for f in audio_files]
    
    # Process files with multiprocessing - model loaded ONCE per worker
    device_str = str(device)
    print(f"⚡ Starting parallel processing with {num_workers} workers...")
    print(f"🔧 Each worker will load the model ONCE at startup (not per file)")
    
    with Pool(processes=num_workers, initializer=init_worker, initargs=(device_str,)) as pool:
        with tqdm(total=len(audio_files), desc="🎵 Extracting features", unit="file") as pbar:
            for success, proc_time, feature_shape, error_msg in pool.imap_unordered(process_single_file, process_args):
                if error_msg == "skipped":
                    stats["skipped"] += 1
                elif error_msg == "silent":
                    stats["skipped"] += 1
                elif success and error_msg is None:
                    stats["processed"] += 1
                    stats["processing_times"].append(proc_time)
                    if feature_shape:
                        stats["feature_shapes"].append(feature_shape)
                else:
                    stats["failed"] += 1
                
                pbar.update(1)
    
    # Calculate final metrics
    total_time = time.time() - overall_start
    avg_time = np.mean(stats["processing_times"]) if stats["processing_times"] else 0
    
    # Print summary
    print("\n" + "="*70)
    print("📊 Feature Extraction Summary")
    print("="*70)
    print(f"✅ Successfully processed: {stats['processed']}/{stats['total_files']}")
    print(f"❌ Failed: {stats['failed']}")
    print(f"⏭️  Skipped: {stats['skipped']}")
    print(f"⏱️  Total time: {total_time/60:.2f} minutes")
    print(f"⚡ Average time per file: {avg_time:.3f}s")
    print(f"🚀 Processing speed: {stats['processed']/total_time if total_time > 0 else 0:.2f} files/sec")
    
    if stats["feature_shapes"]:
        sample_shape = stats["feature_shapes"][0]
        print(f"📦 Feature shape example: {sample_shape}")
        print(f"   (sequence_length={sample_shape[0]}, hidden_size={sample_shape[1]})")
    
    print(f"💾 Output directory: {output_path}")
    print("="*70 + "\n")
    
    return stats

# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main execution function."""
    try:
        # Check GPU availability
        device = check_gpu()
        
        # Define paths for cleaned IEMOCAP audio
        input_dir = "./audio_data/iemocap_clean"
        output_dir = "./audio_data/iemocap_features"
        
        print("\n" + "="*70)
        print("🎙️  Wav2Vec2 Feature Extraction Pipeline - IEMOCAP Dataset")
        print("   CPU-Optimized Feature Extraction Pipeline (Stable)")
        print("="*70 + "\n")
        
        # Run batch feature extraction with multiprocessing
        stats = batch_extract_features(
            input_dir=input_dir,
            output_dir=output_dir,
            device=device
        )
        
        if "error" not in stats:
            print("✅ Feature extraction completed successfully!")
            print(f"   Processed {stats['processed']} files using MacBook Pro M4 Pro")
        else:
            print(f"❌ Error: {stats['error']}")
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Processing interrupted by user!")
    except Exception as e:
        print(f"\n❌ Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
