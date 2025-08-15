# Installation Guide

This guide will help you set up the Amharic LLM Fine-tuning project on your system.

## Prerequisites

### System Requirements

- **Python**: 3.8 or higher (3.9+ recommended)
- **Operating System**: Linux, macOS, or Windows with WSL2
- **Memory**: At least 16GB RAM (32GB+ recommended for large models)
- **Storage**: At least 50GB free space
- **GPU**: NVIDIA GPU with 8GB+ VRAM (optional but recommended)

### CUDA Support (Optional)

For GPU acceleration:
- **CUDA**: 11.8 or 12.1
- **cuDNN**: Compatible version
- **NVIDIA Drivers**: Latest stable version

Check CUDA installation:
```bash
nvcc --version
nvidia-smi
```

## Quick Setup (Automated)

The easiest way to set up the project:

```bash
# Clone the repository
git clone <repository-url>
cd amharic-all-dataset-fine-tuing

# Run automated setup
python scripts/setup.py
```

The setup script will:
- Check Python version
- Detect CUDA availability
- Create virtual environment
- Install all dependencies
- Set up project directories
- Verify installation

## Manual Setup

If you prefer manual installation:

### 1. Clone Repository

```bash
git clone <repository-url>
cd amharic-all-dataset-fine-tuing
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv amharic_llm_env
source amharic_llm_env/bin/activate  # Linux/macOS
# or
amharic_llm_env\Scripts\activate     # Windows

# Using conda
conda create -n amharic_llm python=3.9
conda activate amharic_llm
```

### 3. Install PyTorch

Choose based on your system:

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# Unsloth (choose based on CUDA version)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"  # CUDA 12.1
# or
pip install "unsloth[cu118-new] @ git+https://github.com/unslothai/unsloth.git"  # CUDA 11.8
```

### 5. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "from unsloth import FastLanguageModel; print('Unsloth installed successfully')"
```

## Development Setup

For development and testing:

```bash
# Install development dependencies
pip install pytest pytest-cov black flake8 mypy

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install

# Run tests to verify setup
python tests/run_tests.py
```

## Docker Setup (Alternative)

Using Docker for containerized environment:

```dockerfile
# Dockerfile example
FROM nvidia/cuda:12.1-devel-ubuntu20.04

RUN apt-get update && apt-get install -y python3 python3-pip git

WORKDIR /app
COPY requirements.txt .
RUN pip3 install -r requirements.txt

COPY . .
CMD ["python3", "scripts/train.py"]
```

```bash
# Build and run
docker build -t amharic-llm .
docker run --gpus all -v $(pwd)/data:/app/data amharic-llm
```

## Configuration

### Environment Variables

Optional environment variables:

```bash
# Add to ~/.bashrc or ~/.zshrc
export CUDA_VISIBLE_DEVICES=0  # Use specific GPU
export TOKENIZERS_PARALLELISM=false  # Avoid tokenizer warnings
export WANDB_API_KEY=your_key  # For Weights & Biases logging
export HF_TOKEN=your_token  # For Hugging Face Hub
```

### Hugging Face Authentication

For accessing gated models:

```bash
# Login to Hugging Face
huggingface-cli login

# Or set token
export HF_TOKEN=your_huggingface_token
```

### Weights & Biases Setup

For experiment tracking:

```bash
# Login to W&B
wandb login

# Or set API key
export WANDB_API_KEY=your_wandb_key
```

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

```bash
# Reduce batch size in configs/training_config.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 8

# Enable gradient checkpointing
gradient_checkpointing: true

# Use smaller model
# In configs/model_config.yaml
model_name: "unsloth/llama-3.2-1b-instruct-bnb-4bit"
```

#### 2. Import Errors

```bash
# Ensure virtual environment is activated
source amharic_llm_env/bin/activate

# Reinstall dependencies
pip install --force-reinstall -r requirements.txt

# Check Python path
python -c "import sys; print(sys.path)"
```

#### 3. Unsloth Installation Issues

```bash
# Uninstall and reinstall
pip uninstall unsloth -y
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# For older CUDA versions
pip install "unsloth[cu118-new] @ git+https://github.com/unslothai/unsloth.git"
```

#### 4. Dataset Download Issues

```bash
# Check internet connection
ping huggingface.co

# Clear cache and retry
rm -rf ~/.cache/huggingface/
python scripts/download_datasets.py --force
```

#### 5. Permission Errors

```bash
# Fix permissions
chmod +x scripts/*.py

# Use user installation
pip install --user -r requirements.txt
```

### Performance Optimization

#### Memory Optimization

```yaml
# In configs/training_config.yaml
fp16: true  # or bf16: true for newer GPUs
gradient_checkpointing: true
dataloader_pin_memory: false
remove_unused_columns: true
```

#### Speed Optimization

```yaml
# Enable optimizations
use_flash_attention_2: true
optim: "adamw_torch_fused"  # Faster optimizer
group_by_length: true  # Reduce padding
```

## Verification

After installation, verify everything works:

```bash
# Test data loading
python -c "from src.data_loader import AmharicDatasetLoader; print('Data loader OK')"

# Test preprocessing
python -c "from src.preprocessor import AmharicPreprocessor; print('Preprocessor OK')"

# Test training setup
python -c "from src.trainer import UnslothTrainer; print('Trainer OK')"

# Run quick test
python tests/run_tests.py -m test_data_loader -c TestAmharicDatasetLoader -t test_init
```

## Next Steps

After successful installation:

1. **Download datasets**: `python scripts/download_datasets.py`
2. **Configure training**: Edit `configs/training_config.yaml`
3. **Start training**: `python scripts/train.py`
4. **Monitor progress**: Check logs or W&B dashboard

For detailed usage instructions, see [USAGE.md](USAGE.md).

## Getting Help

If you encounter issues:

1. Check this troubleshooting section
2. Search existing issues in the repository
3. Run the automated setup script
4. Create a new issue with:
   - System information (`python --version`, `nvidia-smi`)
   - Error messages
   - Steps to reproduce

## System-Specific Notes

### macOS

```bash
# Install Xcode command line tools
xcode-select --install

# Use conda for better compatibility
conda install pytorch torchvision torchaudio -c pytorch
```

### Windows

```bash
# Use WSL2 for better compatibility
wsl --install

# Or use conda on Windows
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

### Linux

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install python3-dev build-essential

# For older systems, may need newer Python
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt-get install python3.9
```