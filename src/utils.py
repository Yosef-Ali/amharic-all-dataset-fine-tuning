"""Utility functions for Amharic LLM fine-tuning"""

import os
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np
import torch
from transformers import set_seed
import yaml

logger = logging.getLogger(__name__)


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """
    Save configuration to YAML file
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    logger.info(f"Saved configuration to {config_path}")


def load_json(file_path: str) -> Union[Dict, List]:
    """
    Load JSON file
    
    Args:
        file_path: Path to JSON file
    
    Returns:
        Loaded JSON data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Union[Dict, List], file_path: str, indent: int = 2):
    """
    Save data to JSON file
    
    Args:
        data: Data to save
        file_path: Path to save JSON file
        indent: JSON indentation
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    
    logger.info(f"Saved JSON data to {file_path}")


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
):
    """
    Setup logging configuration
    
    Args:
        level: Logging level
        log_file: Optional log file path
        format_string: Custom format string
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=handlers
    )


def get_device() -> torch.device:
    """
    Get the best available device
    
    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")
    
    return device


def get_model_size(model) -> Dict[str, int]:
    """
    Get model size information
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with model size info
    """
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': param_count,
        'trainable_params': trainable_params,
        'non_trainable_params': param_count - trainable_params,
        'trainable_percentage': (trainable_params / param_count) * 100 if param_count > 0 else 0
    }


def format_number(num: Union[int, float]) -> str:
    """
    Format large numbers with appropriate suffixes
    
    Args:
        num: Number to format
    
    Returns:
        Formatted number string
    """
    if num >= 1e9:
        return f"{num/1e9:.1f}B"
    elif num >= 1e6:
        return f"{num/1e6:.1f}M"
    elif num >= 1e3:
        return f"{num/1e3:.1f}K"
    else:
        return str(int(num))


def create_directory_structure(base_dir: str, structure: Dict[str, Any]):
    """
    Create directory structure from nested dictionary
    
    Args:
        base_dir: Base directory path
        structure: Nested dictionary representing directory structure
    """
    base_path = Path(base_dir)
    
    def create_dirs(current_path: Path, struct: Dict[str, Any]):
        for name, content in struct.items():
            new_path = current_path / name
            
            if isinstance(content, dict):
                new_path.mkdir(parents=True, exist_ok=True)
                create_dirs(new_path, content)
            else:
                new_path.parent.mkdir(parents=True, exist_ok=True)
                if content is not None:
                    with open(new_path, 'w', encoding='utf-8') as f:
                        f.write(str(content))
    
    create_dirs(base_path, structure)
    logger.info(f"Created directory structure at {base_dir}")


def calculate_memory_usage() -> Dict[str, float]:
    """
    Calculate current memory usage
    
    Returns:
        Dictionary with memory usage info
    """
    import psutil
    
    # System memory
    memory = psutil.virtual_memory()
    
    result = {
        'system_memory_total_gb': memory.total / (1024**3),
        'system_memory_used_gb': memory.used / (1024**3),
        'system_memory_available_gb': memory.available / (1024**3),
        'system_memory_percent': memory.percent
    }
    
    # GPU memory if available
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_memory = torch.cuda.get_device_properties(i).total_memory
            gpu_allocated = torch.cuda.memory_allocated(i)
            gpu_reserved = torch.cuda.memory_reserved(i)
            
            result[f'gpu_{i}_memory_total_gb'] = gpu_memory / (1024**3)
            result[f'gpu_{i}_memory_allocated_gb'] = gpu_allocated / (1024**3)
            result[f'gpu_{i}_memory_reserved_gb'] = gpu_reserved / (1024**3)
            result[f'gpu_{i}_memory_free_gb'] = (gpu_memory - gpu_reserved) / (1024**3)
    
    return result


def estimate_training_time(
    num_samples: int,
    batch_size: int,
    num_epochs: int,
    gradient_accumulation_steps: int = 1,
    seconds_per_batch: float = 1.0
) -> Dict[str, float]:
    """
    Estimate training time
    
    Args:
        num_samples: Number of training samples
        batch_size: Batch size
        num_epochs: Number of epochs
        gradient_accumulation_steps: Gradient accumulation steps
        seconds_per_batch: Estimated seconds per batch
    
    Returns:
        Dictionary with time estimates
    """
    effective_batch_size = batch_size * gradient_accumulation_steps
    batches_per_epoch = num_samples // effective_batch_size
    total_batches = batches_per_epoch * num_epochs
    total_seconds = total_batches * seconds_per_batch
    
    return {
        'batches_per_epoch': batches_per_epoch,
        'total_batches': total_batches,
        'estimated_seconds': total_seconds,
        'estimated_minutes': total_seconds / 60,
        'estimated_hours': total_seconds / 3600,
        'estimated_days': total_seconds / (3600 * 24)
    }


def validate_config(config: Dict[str, Any], required_keys: List[str]) -> bool:
    """
    Validate configuration has required keys
    
    Args:
        config: Configuration dictionary
        required_keys: List of required keys (supports nested keys with dots)
    
    Returns:
        True if valid, False otherwise
    """
    def get_nested_value(d: Dict, key: str) -> Any:
        keys = key.split('.')
        value = d
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return None
        return value
    
    missing_keys = []
    for key in required_keys:
        if get_nested_value(config, key) is None:
            missing_keys.append(key)
    
    if missing_keys:
        logger.error(f"Missing required configuration keys: {missing_keys}")
        return False
    
    return True


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge multiple configuration dictionaries
    
    Args:
        configs: Configuration dictionaries to merge
    
    Returns:
        Merged configuration
    """
    def deep_merge(dict1: Dict, dict2: Dict) -> Dict:
        result = dict1.copy()
        for key, value in dict2.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    merged = {}
    for config in configs:
        if config:
            merged = deep_merge(merged, config)
    
    return merged


def cleanup_checkpoints(checkpoint_dir: str, keep_last: int = 3):
    """
    Clean up old checkpoints, keeping only the most recent ones
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last: Number of recent checkpoints to keep
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        return
    
    # Find all checkpoint directories
    checkpoints = []
    for item in checkpoint_path.iterdir():
        if item.is_dir() and item.name.startswith('checkpoint-'):
            try:
                step = int(item.name.split('-')[1])
                checkpoints.append((step, item))
            except (ValueError, IndexError):
                continue
    
    # Sort by step number and keep only the most recent
    checkpoints.sort(key=lambda x: x[0])
    to_remove = checkpoints[:-keep_last] if len(checkpoints) > keep_last else []
    
    for step, checkpoint_path in to_remove:
        try:
            import shutil
            shutil.rmtree(checkpoint_path)
            logger.info(f"Removed old checkpoint: {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Failed to remove checkpoint {checkpoint_path}: {e}")


class ProgressTracker:
    """Simple progress tracking utility"""
    
    def __init__(self, total_steps: int, log_interval: int = 100):
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.current_step = 0
        self.start_time = None
    
    def start(self):
        """Start tracking"""
        import time
        self.start_time = time.time()
        logger.info(f"Starting progress tracking for {self.total_steps} steps")
    
    def update(self, step: int, metrics: Optional[Dict[str, float]] = None):
        """Update progress"""
        self.current_step = step
        
        if step % self.log_interval == 0 or step == self.total_steps:
            self._log_progress(metrics)
    
    def _log_progress(self, metrics: Optional[Dict[str, float]] = None):
        """Log current progress"""
        import time
        
        if self.start_time is None:
            return
        
        elapsed = time.time() - self.start_time
        progress = self.current_step / self.total_steps
        eta = elapsed / progress - elapsed if progress > 0 else 0
        
        log_msg = f"Step {self.current_step}/{self.total_steps} ({progress:.1%}) - "
        log_msg += f"Elapsed: {elapsed:.0f}s, ETA: {eta:.0f}s"
        
        if metrics:
            metric_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
            log_msg += f" - {metric_str}"
        
        logger.info(log_msg)


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test number formatting
    print(f"1500 -> {format_number(1500)}")
    print(f"1500000 -> {format_number(1500000)}")
    print(f"1500000000 -> {format_number(1500000000)}")
    
    # Test memory usage
    memory_info = calculate_memory_usage()
    print(f"System memory usage: {memory_info['system_memory_percent']:.1f}%")
    
    # Test training time estimation
    time_est = estimate_training_time(10000, 4, 3, 2, 1.5)
    print(f"Estimated training time: {time_est['estimated_hours']:.1f} hours")