"""
GPU Setup Verification Script
Tests all GPU components and provides diagnostic information
"""

import sys

def check_pytorch():
    """Check PyTorch installation and MPS (Metal Performance Shaders) availability for Apple Silicon."""
    print("\n" + "="*70)
    print("🔍 Checking PyTorch Installation")
    print("="*70)
    
    try:
        import torch  # type: ignore
        import platform
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"✅ Platform: {platform.machine()}")
        
        # Check for MPS (Apple Silicon GPU)
        if torch.backends.mps.is_available():
            print(f"✅ MPS (Metal) available: True")
            print(f"✅ MPS built: {torch.backends.mps.is_built()}")
            
            # Test MPS tensor operations
            device = torch.device("mps")
            x = torch.randn(1000, 1000, device=device)
            y = x @ x.T
            print(f"✅ MPS tensor operations: Working (test passed)")
            del x, y
            
            # Get system info
            import subprocess
            try:
                chip_info = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
                print(f"✅ Chip: {chip_info}")
            except:
                pass
            
            return True
        else:
            print("\n⚠️  MPS not available!")
            print("   Reasons:")
            print("   1. Not running on Apple Silicon Mac")
            print("   2. PyTorch version doesn't support MPS")
            print("   3. macOS version too old (requires macOS 12.3+)")
            print("\n   Install PyTorch with MPS support:")
            print("   pip3 install --upgrade torch torchvision torchaudio")
            return False
            
    except ImportError:
        print("❌ PyTorch not installed!")
        print("   Install with: pip3 install torch torchvision torchaudio")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def check_torchaudio():
    """Check torchaudio installation."""
    print("\n" + "="*70)
    print("🎵 Checking torchaudio")
    print("="*70)
    
    try:
        import torchaudio  # type: ignore
        print(f"✅ torchaudio version: {torchaudio.__version__}")
        
        # Test resampler on MPS
        import torch  # type: ignore
        if torch.backends.mps.is_available():
            device = torch.device('mps')
            resampler = torchaudio.transforms.Resample(44100, 16000).to(device)
            test_audio = torch.randn(1, 44100).to(device)
            result = resampler(test_audio)
            print(f"✅ MPS resampling: Working (test passed)")
            del resampler, test_audio, result
        else:
            print(f"⚠️  MPS not available, testing on CPU")
            resampler = torchaudio.transforms.Resample(44100, 16000)
            test_audio = torch.randn(1, 44100)
            result = resampler(test_audio)
            print(f"✅ CPU resampling: Working (test passed)")
        
        return True
    except ImportError:
        print("❌ torchaudio not installed!")
        print("   Install with: pip3 install torchaudio")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def check_deepfilternet():
    """Check DeepFilterNet 2 installation."""
    print("\n" + "="*70)
    print("🔊 Checking DeepFilterNet 2")
    print("="*70)
    
    try:
        import torch  # type: ignore
        from df.enhance import init_df  # type: ignore
        print(f"✅ DeepFilterNet 2 (df package) installed")
        
        # Try to initialize the model
        try:
            model, state, _ = init_df()
            print(f"✅ DeepFilterNet 2 model initialized successfully")
            print(f"   Model type: {type(model).__name__}")
            
            # Check if model can use MPS
            if torch.backends.mps.is_available():
                model = model.to('mps')
                print(f"   ✅ Model moved to MPS (Apple Silicon GPU) successfully")
            else:
                print(f"   ⚠️  MPS not available, using CPU")
            
            return True
                
        except Exception as e:
            print(f"⚠️  Could not initialize DeepFilterNet 2 model: {str(e)}")
            return False
            
    except ImportError:
        print("❌ DeepFilterNet 2 not installed!")
        print("   Install with: pip3 install deepfilternet")
        print("   Or: pip3 install df")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


def check_dependencies():
    """Check other dependencies."""
    print("\n" + "="*70)
    print("📦 Checking Other Dependencies")
    print("="*70)
    
    deps = {
        'numpy': 'NumPy',
        'tqdm': 'tqdm (progress bars)',
    }
    
    all_ok = True
    for module, name in deps.items():
        try:
            __import__(module)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} not installed")
            all_ok = False
    
    return all_ok


def check_audio_files():
    """Check if audio files exist."""
    print("\n" + "="*70)
    print("📁 Checking Audio Files")
    print("="*70)
    
    from pathlib import Path
    
    # Check the database directory
    audio_dir = Path("database/mcv-sps-st")
    if audio_dir.exists():
        audio_files = list(audio_dir.glob("**/*.mp3"))
        if audio_files:
            print(f"✅ Found {len(audio_files)} MP3 files in {audio_dir}")
            return True
        else:
            print(f"⚠️  No MP3 files found in {audio_dir}")
            print("   Add audio files to process")
            return False
    else:
        print(f"⚠️  Directory not found: {audio_dir}")
        print("   Create directory and add audio files")
        return False


def main():
    """Run all verification checks."""
    print("\n" + "="*70)
    print("🔬 Apple Silicon (M4 Pro) Audio Processing - Setup Verification")
    print("="*70)
    
    results = {
        "PyTorch": check_pytorch(),
        "torchaudio": check_torchaudio(),
        "DeepFilterNet": check_deepfilternet(),
        "Dependencies": check_dependencies(),
        "Audio Files": check_audio_files()
    }
    
    # Summary
    print("\n" + "="*70)
    print("📋 Verification Summary")
    print("="*70)
    
    for component, status in results.items():
        emoji = "✅" if status else "❌"
        print(f"{emoji} {component}: {'PASS' if status else 'FAIL'}")
    
    all_passed = all(results.values())
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 All checks passed! Ready for MPS-accelerated processing on Apple Silicon.")
        print("\n🚀 Run: cd src && python3 audio_preprocessing.py")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("\n📚 See GPU_SETUP.md for detailed instructions")
    print("="*70 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
