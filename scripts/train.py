#!/usr/bin/env python3
"""
Main training script for Amharic LLM fine-tuning
"""

import os
import sys
import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_loader import AmharicDatasetLoader
from trainer import UnslothTrainer
from preprocessor import AmharicPreprocessor


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    level = getattr(logging, log_level.upper())
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def merge_configs(*configs) -> Dict:
    """Merge multiple configuration dictionaries"""
    merged = {}
    for config in configs:
        if config:
            merged.update(config)
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Amharic LLM with Unsloth optimization"
    )
    
    # Configuration files
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training configuration file"
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model_config.yaml",
        help="Path to model configuration file"
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="configs/dataset_config.yaml",
        help="Path to dataset configuration file"
    )
    
    # Training parameters (override config)
    parser.add_argument(
        "--model-name",
        type=str,
        help="Model name to use (overrides config)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        help="Number of training epochs (overrides config)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Training batch size (overrides config)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        help="Maximum sequence length (overrides config)"
    )
    
    # Data options
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Data directory"
    )
    parser.add_argument(
        "--use-unified",
        action="store_true",
        help="Use pre-created unified dataset"
    )
    parser.add_argument(
        "--create-unified",
        action="store_true",
        help="Create unified dataset if it doesn't exist"
    )
    
    # Training options
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        help="Resume training from checkpoint"
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=["test", "dev", "prod", "quality"],
        help="Use predefined training profile"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform dry run without actual training"
    )
    
    # Export options
    parser.add_argument(
        "--save-gguf",
        action="store_true",
        help="Save model in GGUF format after training"
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push model to Hugging Face Hub after training"
    )
    parser.add_argument(
        "--hub-repo-name",
        type=str,
        help="Repository name for Hugging Face Hub"
    )
    
    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--log-file",
        type=str,
        help="Log file path"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else args.log_level
    setup_logging(log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Amharic LLM fine-tuning...")
    
    try:
        # Load configurations
        logger.info("Loading configurations...")
        training_config = load_config(args.config) if os.path.exists(args.config) else {}
        model_config = load_config(args.model_config) if os.path.exists(args.model_config) else {}
        dataset_config = load_config(args.dataset_config) if os.path.exists(args.dataset_config) else {}
        
        # Apply profile if specified
        if args.profile and 'profiles' in training_config:
            profile_config = training_config['profiles'].get(args.profile, {})
            logger.info(f"Applying training profile: {args.profile}")
            training_config.update(profile_config)
        
        # Override with command line arguments
        overrides = {}
        if args.model_name:
            overrides['model'] = {'name': args.model_name}
        if args.output_dir:
            overrides['output'] = {'output_dir': args.output_dir}
        if args.num_epochs:
            overrides['training'] = {'num_train_epochs': args.num_epochs}
        if args.batch_size:
            overrides.setdefault('training', {})['per_device_train_batch_size'] = args.batch_size
        if args.learning_rate:
            overrides.setdefault('training', {})['learning_rate'] = args.learning_rate
        if args.max_seq_length:
            overrides.setdefault('model', {})['max_seq_length'] = args.max_seq_length
        
        # Merge all configurations
        config = merge_configs(training_config, model_config, dataset_config, overrides)
        
        logger.info(f"Final configuration loaded with {len(config)} sections")
        
        if args.dry_run:
            logger.info("Dry run mode - configuration loaded successfully")
            logger.info(f"Model: {config.get('model', {}).get('name', 'Not specified')}")
            logger.info(f"Output dir: {config.get('output', {}).get('output_dir', 'Not specified')}")
            return
        
        # Load dataset
        logger.info("Loading dataset...")
        data_loader = AmharicDatasetLoader(data_dir=args.data_dir)
        
        if args.use_unified:
            # Load pre-created unified dataset
            try:
                dataset = data_loader.load_unified_dataset()
                logger.info(f"Loaded unified dataset with {len(dataset['train'])} training samples")
            except FileNotFoundError:
                if args.create_unified:
                    logger.info("Unified dataset not found, creating...")
                    data_loader.download_all()
                    dataset = data_loader.create_unified_dataset()
                else:
                    raise FileNotFoundError("Unified dataset not found. Use --create-unified to create it.")
        else:
            # Download and create dataset
            logger.info("Downloading datasets...")
            data_loader.download_all()
            dataset = data_loader.create_unified_dataset()
        
        # Preprocess dataset
        logger.info("Preprocessing dataset...")
        preprocessor = AmharicPreprocessor(config.get('processing', {}))
        dataset = preprocessor.process_dataset(dataset)
        
        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = UnslothTrainer(config)
        
        # Setup model
        model_name = config.get('model', {}).get('name')
        if not model_name:
            raise ValueError("Model name not specified in configuration")
        
        logger.info(f"Setting up model: {model_name}")
        trainer.setup_model(model_name)
        
        # Start training
        logger.info("Starting training...")
        trainer.train(
            train_dataset=dataset['train'],
            eval_dataset=dataset.get('validation'),
            resume_from_checkpoint=args.resume_from_checkpoint
        )
        
        # Save model
        output_dir = config.get('output', {}).get('output_dir', './outputs/final_model')
        logger.info(f"Saving model to {output_dir}")
        trainer.save_model(output_dir)
        
        # Export to GGUF if requested
        if args.save_gguf:
            logger.info("Exporting to GGUF format...")
            gguf_dir = f"{output_dir}_gguf"
            trainer.save_model_gguf(gguf_dir)
        
        # Push to Hub if requested
        if args.push_to_hub:
            repo_name = args.hub_repo_name or config.get('export', {}).get('hub', {}).get('repo_name')
            if repo_name:
                logger.info(f"Pushing model to Hugging Face Hub: {repo_name}")
                trainer.push_to_hub(repo_name)
            else:
                logger.warning("Hub repository name not specified, skipping push to hub")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        if args.verbose:
            logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()