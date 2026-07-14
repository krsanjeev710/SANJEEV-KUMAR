"""
Install required GUI dependencies for the attendance system
"""

import subprocess
import sys

def install_packages():
    """Install required packages"""
    packages = [
        'pillow',
        'opencv-python',
        'face-recognition',
        'pandas',
        'numpy',
    ]
    
    print("\n" + "="*60)
    print("Installing Required Packages...")
    print("="*60)
    
    for package in packages:
        print(f"\n📦 Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    print("\n" + "="*60)
    print("✅ All packages installed successfully!")
    print("="*60)

if __name__ == "__main__":
    try:
        install_packages()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)
