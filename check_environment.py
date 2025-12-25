"""
Environment Checker - Detects current setup and provides installation guidance
"""

import subprocess
import sys

def run_command(cmd):
    """Run a command and return output."""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        return result.stdout.strip()
    except:
        return None

def check_apple_silicon():
    """Check if Apple Silicon GPU is available."""
    print("="*70)
    print("🍎 Checking Apple Silicon GPU")
    print("="*70)
    
    # Check if running on Apple Silicon
    import platform
    machine = platform.machine()
    
    if machine == 'arm64':
        print(f"✅ Apple Silicon detected: {machine}")
        
        # Try to get chip info
        chip_info = run_command("sysctl -n machdep.cpu.brand_string")
        if chip_info:
            print(f"✅ Chip: {chip_info}")
        
        # Check macOS version
        macos_version = run_command("sw_vers -productVersion")
        if macos_version:
            print(f"✅ macOS version: {macos_version}")
            
            # macOS 12.3+ required for MPS
            version_parts = macos_version.split('.')
            major = int(version_parts[0])
            minor = int(version_parts[1]) if len(version_parts) > 1 else 0
            
            if major >= 13 or (major == 12 and minor >= 3):
                print(f"✅ macOS version supports MPS (Metal Performance Shaders)")
                return "mps"
            else:
                print(f"⚠️  macOS {macos_version} detected. MPS requires macOS 12.3+")
                return None
        
        return "mps"
    else:
        print(f"❌ Not running on Apple Silicon (detected: {machine})")
        print("   This script is optimized for Apple Silicon Macs")
        return None

def check_python_version():
    """Check Python version."""
    print("\n" + "="*70)
    print("🐍 Checking Python Version")
    print("="*70)
    
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and 8 <= version.minor <= 13:
        print("✅ Python version compatible with PyTorch")
        return True
    else:
        print("⚠️  Python version may not be compatible")
        print("   Recommended: Python 3.8 - 3.13")
        return False

def check_current_packages():
    """Check currently installed packages."""
    print("\n" + "="*70)
    print("📦 Checking Installed Packages")
    print("="*70)
    
    packages = {
        'torch': 'PyTorch',
        'torchaudio': 'torchaudio',
        'pvkoala': 'Picovoice Koala',
        'tqdm': 'tqdm',
        'numpy': 'NumPy'
    }
    
    installed = {}
    
    for pkg, name in packages.items():
        try:
            mod = __import__(pkg)
            version = getattr(mod, '__version__', 'unknown')
            print(f"✅ {name}: {version}")
            installed[pkg] = version
            
            # Check if PyTorch has MPS support
            if pkg == 'torch':
                mps_available = mod.backends.mps.is_available() if hasattr(mod.backends, 'mps') else False
                mps_built = mod.backends.mps.is_built() if hasattr(mod.backends, 'mps') else False
                print(f"   MPS available: {mps_available}")
                print(f"   MPS built: {mps_built}")
                if not mps_available and not mps_built:
                    print(f"   ⚠️  PyTorch installed WITHOUT MPS support!")
                
        except ImportError:
            print(f"❌ {name}: Not installed")
    
    return installed

def generate_installation_commands(gpu_version):
    """Generate installation commands based on detected setup."""
    print("\n" + "="*70)
    print("🔧 Recommended Installation Commands")
    print("="*70)
    
    if gpu_version == "mps":
        print(f"\n💻 For your Apple Silicon Mac, run:\n")
        
        print("# Step 1: Uninstall existing PyTorch (if any)")
        print("pip3 uninstall -y torch torchvision torchaudio\n")
        
        print("# Step 2: Install PyTorch with MPS support")
        print("pip3 install --upgrade torch torchvision torchaudio")
        
        print("\n# Step 3: Install other dependencies")
        print("pip3 install pvkoala tqdm numpy")
        
        print("\n# Step 4: Verify installation")
        print("python3 verify_gpu.py")
        
    else:
        print("\n⚠️  Apple Silicon GPU not detected. Installing CPU-only version:\n")
        print("pip3 install torch torchvision torchaudio")
        print("pip3 install pvkoala tqdm numpy")
        print("\nNote: Processing will be slower without GPU acceleration.")

def main():
    print("\n" + "="*70)
    print("🔍 Apple Silicon Audio Processing - Environment Checker")
    print("="*70)
    
    # Check components
    python_ok = check_python_version()
    gpu_version = check_apple_silicon()
    installed = check_current_packages()
    
    # Generate recommendations
    generate_installation_commands(gpu_version)
    
    # Final advice
    print("\n" + "="*70)
    print("📋 Next Steps")
    print("="*70)
    
    if gpu_version and 'torch' not in installed:
        print("\n1. Run the installation commands above")
        print("2. Verify with: python3 verify_gpu.py")
        print("3. Process audio: cd src && python3 audio_preprocessing.py")
    elif gpu_version and 'torch' in installed:
        try:
            import torch  # type: ignore
            if torch.backends.mps.is_available():
                print("\n✅ Your environment is ready!")
                print("   Run: cd src && python3 audio_preprocessing.py")
            else:
                print("\n⚠️  PyTorch installed without MPS support")
                print("   Reinstall using commands above for GPU acceleration")
        except:
            pass
    else:
        print("\n⚠️  No GPU detected - will run on CPU (slower)")
        print("   Run: cd src && python3 audio_preprocessing.py")
    
    print("\n📚 Documentation:")
    print("   - Quick Start: QUICK_START.md")
    print("   - Setup Guide: GPU_SETUP.md")
    print("   - What Changed: TRANSFORMATION_SUMMARY.md")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
