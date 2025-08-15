#!/usr/bin/env python3
"""Setup script for Amharic LLM Fine-tuning project"""

import os
import sys
import subprocess
import argparse
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def run_command(cmd: List[str], check: bool = True, capture_output: bool = False) -> subprocess.CompletedProcess:
    """Run a command and handle errors"""
    logger.info(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(
            cmd,
            check=check,
            capture_output=capture_output,
            text=True
        )
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {' '.join(cmd)}")
        logger.error(f"Error: {e}")
        if capture_output and e.stdout:
            logger.error(f"Stdout: {e.stdout}")
        if capture_output and e.stderr:
            logger.error(f"Stderr: {e.stderr}")
        raise


def check_python_version():
    """Check if Python version is compatible"""
    logger.info("Checking Python version...")
    
    version = sys.version_info
    if version.major != 3 or version.minor < 8:
        raise RuntimeError(
            f"Python 3.8+ is required, but you have {version.major}.{version.minor}.{version.micro}"
        )
    
    logger.info(f"Python version: {version.major}.{version.minor}.{version.micro} ✓")


def check_cuda_availability():
    """Check CUDA availability and version"""
    logger.info("Checking CUDA availability...")
    
    try:
        result = run_command(['nvidia-smi'], capture_output=True, check=False)
        if result.returncode == 0:
            logger.info("NVIDIA GPU detected ✓")
            
            # Try to get CUDA version
            try:
                result = run_command(['nvcc', '--version'], capture_output=True, check=False)
                if result.returncode == 0:
                    logger.info("CUDA toolkit detected ✓")
                else:
                    logger.warning("CUDA toolkit not found. You may need to install it.")
            except FileNotFoundError:
                logger.warning("nvcc not found. CUDA toolkit may not be installed.")
        else:
            logger.warning("No NVIDIA GPU detected. Will use CPU-only installation.")
            return False
    except FileNotFoundError:
        logger.warning("nvidia-smi not found. No NVIDIA GPU detected.")
        return False
    
    return True


def create_virtual_environment(env_name: str = "amharic_llm"):
    """Create a virtual environment"""
    logger.info(f"Creating virtual environment: {env_name}")
    
    env_path = Path(env_name)
    if env_path.exists():
        logger.info(f"Virtual environment {env_name} already exists")
        return env_path
    
    run_command([sys.executable, '-m', 'venv', env_name])
    logger.info(f"Virtual environment created: {env_path.absolute()}")
    
    return env_path


def get_pip_executable(env_path: Optional[Path] = None) -> str:
    """Get pip executable path"""
    if env_path:
        if sys.platform == "win32":
            return str(env_path / "Scripts" / "pip")
        else:
            return str(env_path / "bin" / "pip")
    else:
        return "pip"


def install_pytorch(env_path: Optional[Path] = None, cuda_available: bool = True):
    """Install PyTorch with appropriate CUDA support"""
    logger.info("Installing PyTorch...")
    
    pip_cmd = get_pip_executable(env_path)
    
    if cuda_available:
        # Install PyTorch with CUDA support
        cmd = [
            pip_cmd, 'install', 'torch', 'torchvision', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/cu118'
        ]
    else:
        # Install CPU-only PyTorch
        cmd = [
            pip_cmd, 'install', 'torch', 'torchvision', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/cpu'
        ]
    
    run_command(cmd)
    logger.info("PyTorch installed ✓")


def install_requirements(env_path: Optional[Path] = None, requirements_file: str = "requirements.txt"):
    """Install requirements from requirements.txt"""
    logger.info(f"Installing requirements from {requirements_file}...")
    
    if not os.path.exists(requirements_file):
        logger.error(f"Requirements file not found: {requirements_file}")
        return
    
    pip_cmd = get_pip_executable(env_path)
    
    # Read requirements and filter out PyTorch (already installed)
    with open(requirements_file, 'r') as f:
        requirements = f.readlines()
    
    # Filter out PyTorch-related packages and Unsloth (will install separately)
    filtered_requirements = []
    for req in requirements:
        req = req.strip()
        if req and not req.startswith('#'):
            if not any(pkg in req.lower() for pkg in ['torch', 'unsloth']):
                filtered_requirements.append(req)
    
    # Install filtered requirements
    if filtered_requirements:
        # Create temporary requirements file
        temp_req_file = "temp_requirements.txt"
        with open(temp_req_file, 'w') as f:
            f.write('\n'.join(filtered_requirements))
        
        try:
            run_command([pip_cmd, 'install', '-r', temp_req_file])
        finally:
            if os.path.exists(temp_req_file):
                os.remove(temp_req_file)
    
    logger.info("Requirements installed ✓")


def install_unsloth(env_path: Optional[Path] = None, cuda_available: bool = True):
    """Install Unsloth with appropriate CUDA support"""
    logger.info("Installing Unsloth...")
    
    pip_cmd = get_pip_executable(env_path)
    
    if cuda_available:
        # Try CUDA 12.1 first, then fall back to 11.8
        try:
            run_command([pip_cmd, 'install', 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'])
            logger.info("Unsloth installed with CUDA 12.1 support ✓")
        except subprocess.CalledProcessError:
            logger.warning("Failed to install Unsloth with CUDA 12.1, trying CUDA 11.8...")
            try:
                run_command([pip_cmd, 'install', 'unsloth[cu118] @ git+https://github.com/unslothai/unsloth.git'])
                logger.info("Unsloth installed with CUDA 11.8 support ✓")
            except subprocess.CalledProcessError:
                logger.error("Failed to install Unsloth with CUDA support")
                raise
    else:
        # CPU-only installation (not recommended for training)
        logger.warning("Installing Unsloth for CPU (not recommended for training)")
        run_command([pip_cmd, 'install', 'unsloth @ git+https://github.com/unslothai/unsloth.git'])
        logger.info("Unsloth installed (CPU-only) ✓")


def setup_directories():
    """Create necessary directories"""
    logger.info("Setting up directories...")
    
    directories = [
        'data',
        'models',
        'outputs',
        'outputs/checkpoints',
        'outputs/logs',
        'outputs/models',
        'tests',
        'notebooks'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.debug(f"Created directory: {directory}")
    
    logger.info("Directories created ✓")


def create_env_activation_script(env_path: Path):
    """Create a script to activate the environment"""
    logger.info("Creating activation script...")
    
    if sys.platform == "win32":
        activate_script = env_path / "Scripts" / "activate.bat"
        script_content = f"@echo off\ncall {activate_script}\necho Amharic LLM environment activated!\n"
        script_name = "activate_env.bat"
    else:
        activate_script = env_path / "bin" / "activate"
        script_content = f"#!/bin/bash\nsource {activate_script}\necho 'Amharic LLM environment activated!'\n"
        script_name = "activate_env.sh"
    
    with open(script_name, 'w') as f:
        f.write(script_content)
    
    if sys.platform != "win32":
        os.chmod(script_name, 0o755)
    
    logger.info(f"Activation script created: {script_name} ✓")


def verify_installation(env_path: Optional[Path] = None):
    """Verify that the installation was successful"""
    logger.info("Verifying installation...")
    
    pip_cmd = get_pip_executable(env_path)
    python_cmd = get_pip_executable(env_path).replace('pip', 'python')
    
    # Check if key packages are installed
    packages_to_check = [
        'torch',
        'transformers',
        'datasets',
        'accelerate',
        'peft',
        'trl',
        'unsloth'
    ]
    
    for package in packages_to_check:
        try:
            result = run_command([pip_cmd, 'show', package], capture_output=True)
            if result.returncode == 0:
                logger.info(f"{package} ✓")
            else:
                logger.warning(f"{package} not found")
        except subprocess.CalledProcessError:
            logger.warning(f"{package} not found")
    
    # Test PyTorch CUDA availability
    try:
        test_script = """
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.get_device_name(0)}")
"""
        
        result = run_command([python_cmd, '-c', test_script], capture_output=True)
        if result.returncode == 0:
            logger.info("PyTorch verification:")
            for line in result.stdout.strip().split('\n'):
                logger.info(f"  {line}")
        else:
            logger.warning("PyTorch verification failed")
    except Exception as e:
        logger.warning(f"PyTorch verification failed: {e}")
    
    logger.info("Installation verification completed ✓")


def print_next_steps(env_path: Optional[Path] = None):
    """Print next steps for the user"""
    print("\n" + "="*60)
    print("SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    if env_path:
        print(f"\nVirtual environment created at: {env_path.absolute()}")
        
        if sys.platform == "win32":
            print(f"\nTo activate the environment, run:")
            print(f"  {env_path / 'Scripts' / 'activate.bat'}")
            print(f"\nOr use the activation script:")
            print(f"  activate_env.bat")
        else:
            print(f"\nTo activate the environment, run:")
            print(f"  source {env_path / 'bin' / 'activate'}")
            print(f"\nOr use the activation script:")
            print(f"  source activate_env.sh")
    
    print("\nNext steps:")
    print("1. Download datasets:")
    print("   python scripts/download_datasets.py")
    
    print("\n2. Start training:")
    print("   python scripts/train.py --config configs/training_config.yaml")
    
    print("\n3. Run inference:")
    print("   python scripts/inference.py --model path/to/your/model")
    
    print("\n4. Evaluate model:")
    print("   python scripts/evaluate.py --model path/to/your/model")
    
    print("\nFor more information, check the README.md file.")
    print("\nHappy fine-tuning! 🚀")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Setup Amharic LLM Fine-tuning environment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--env-name',
        type=str,
        default='amharic_llm',
        help="Name of the virtual environment to create"
    )
    
    parser.add_argument(
        '--no-venv',
        action='store_true',
        help="Skip virtual environment creation"
    )
    
    parser.add_argument(
        '--cpu-only',
        action='store_true',
        help="Force CPU-only installation (no CUDA)"
    )
    
    parser.add_argument(
        '--skip-pytorch',
        action='store_true',
        help="Skip PyTorch installation"
    )
    
    parser.add_argument(
        '--skip-unsloth',
        action='store_true',
        help="Skip Unsloth installation"
    )
    
    parser.add_argument(
        '--requirements',
        type=str,
        default='requirements.txt',
        help="Path to requirements file"
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Show what would be done without executing"
    )
    
    return parser.parse_args()


def main():
    """Main setup function"""
    args = parse_args()
    
    setup_logging(args.verbose)
    
    if args.dry_run:
        logger.info("DRY RUN MODE - showing what would be done:")
        logger.info(f"Environment name: {args.env_name}")
        logger.info(f"Skip virtual environment: {args.no_venv}")
        logger.info(f"CPU-only installation: {args.cpu_only}")
        logger.info(f"Skip PyTorch: {args.skip_pytorch}")
        logger.info(f"Skip Unsloth: {args.skip_unsloth}")
        logger.info(f"Requirements file: {args.requirements}")
        return 0
    
    try:
        logger.info("Starting Amharic LLM Fine-tuning setup...")
        
        # Check Python version
        check_python_version()
        
        # Check CUDA availability
        cuda_available = not args.cpu_only and check_cuda_availability()
        
        # Create virtual environment
        env_path = None
        if not args.no_venv:
            env_path = create_virtual_environment(args.env_name)
            create_env_activation_script(env_path)
        
        # Install PyTorch
        if not args.skip_pytorch:
            install_pytorch(env_path, cuda_available)
        
        # Install other requirements
        install_requirements(env_path, args.requirements)
        
        # Install Unsloth
        if not args.skip_unsloth:
            install_unsloth(env_path, cuda_available)
        
        # Setup directories
        setup_directories()
        
        # Verify installation
        verify_installation(env_path)
        
        # Print next steps
        print_next_steps(env_path)
        
        return 0
        
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())