"""
Training pipeline with Unsloth optimization
"""

import os
import logging
from typing import Dict, Optional, Union
from pathlib import Path
import torch
from datasets import Dataset, DatasetDict
from transformers import TrainingArguments, DataCollatorForLanguageModeling
from trl import SFTTrainer
from unsloth import FastLanguageModel
from peft import LoraConfig
import yaml

logger = logging.getLogger(__name__)


class UnslothTrainer:
    """
    Trainer class using Unsloth optimizations
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize trainer
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        Load configuration from file or use defaults
        """
        default_config = {
            'model': {
                'name': 'unsloth/llama-3.2-3b-instruct-bnb-4bit',
                'max_seq_length': 2048,
                'dtype': None,
                'load_in_4bit': True,
            },
            'lora': {
                'r': 16,
                'lora_alpha': 16,
                'lora_dropout': 0,
                'bias': 'none',
                'target_modules': [
                    'q_proj', 'k_proj', 'v_proj', 'o_proj',
                    'gate_proj', 'up_proj', 'down_proj'
                ],
                'use_gradient_checkpointing': 'unsloth',
                'random_state': 3407,
                'use_rslora': False,
            },
            'training': {
                'per_device_train_batch_size': 2,
                'gradient_accumulation_steps': 4,
                'warmup_steps': 100,
                'max_steps': 1000,
                'learning_rate': 2e-4,
                'logging_steps': 10,
                'save_steps': 250,
                'eval_steps': 250,
                'optim': 'adamw_8bit',
                'weight_decay': 0.01,
                'lr_scheduler_type': 'linear',
                'seed': 3407,
                'output_dir': './outputs/checkpoints',
                'save_strategy': 'steps',
                'evaluation_strategy': 'steps',
                'load_best_model_at_end': True,
                'metric_for_best_model': 'eval_loss',
                'greater_is_better': False,
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                loaded_config = yaml.safe_load(f)
                # Merge with defaults
                for key in default_config:
                    if key in loaded_config:
                        default_config[key].update(loaded_config[key])
        
        return default_config
    
    def setup_model(self, model_name: Optional[str] = None):
        """
        Setup model and tokenizer with Unsloth optimizations
        
        Args:
            model_name: Override model name from config
        """
        model_config = self.config['model']
        if model_name:
            model_config['name'] = model_name
        
        logger.info(f"Loading model: {model_config['name']}")
        
        # Load with Unsloth
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_config['name'],
            max_seq_length=model_config['max_seq_length'],
            dtype=model_config['dtype'],
            load_in_4bit=model_config['load_in_4bit'],
        )
        
        # Add special tokens for Amharic
        special_tokens = {
            "additional_special_tokens": ["<amh>", "</amh>", "<eth>", "</eth>"]
        }
        self.tokenizer.add_special_tokens(special_tokens)
        self.model.resize_token_embeddings(len(self.tokenizer))
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Add LoRA adapters
        logger.info("Adding LoRA adapters...")
        lora_config = self.config['lora']
        
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_config['r'],
            target_modules=lora_config['target_modules'],
            lora_alpha=lora_config['lora_alpha'],
            lora_dropout=lora_config['lora_dropout'],
            bias=lora_config['bias'],
            use_gradient_checkpointing=lora_config['use_gradient_checkpointing'],
            random_state=lora_config['random_state'],
            use_rslora=lora_config['use_rslora'],
        )
        
        logger.info("Model setup complete!")
        
    def create_training_arguments(self) -> TrainingArguments:
        """
        Create training arguments
        """
        train_config = self.config['training']
        
        # Check for GPU
        fp16 = not torch.cuda.is_bf16_supported()
        bf16 = torch.cuda.is_bf16_supported()
        
        return TrainingArguments(
            output_dir=train_config['output_dir'],
            per_device_train_batch_size=train_config['per_device_train_batch_size'],
            gradient_accumulation_steps=train_config['gradient_accumulation_steps'],
            warmup_steps=train_config['warmup_steps'],
            max_steps=train_config['max_steps'],
            learning_rate=train_config['learning_rate'],
            logging_steps=train_config['logging_steps'],
            save_steps=train_config['save_steps'],
            eval_steps=train_config.get('eval_steps', train_config['save_steps']),
            optim=train_config['optim'],
            weight_decay=train_config['weight_decay'],
            lr_scheduler_type=train_config['lr_scheduler_type'],
            seed=train_config['seed'],
            save_strategy=train_config['save_strategy'],
            evaluation_strategy=train_config.get('evaluation_strategy', 'steps'),
            load_best_model_at_end=train_config.get('load_best_model_at_end', True),
            metric_for_best_model=train_config.get('metric_for_best_model', 'eval_loss'),
            greater_is_better=train_config.get('greater_is_better', False),
            fp16=fp16,
            bf16=bf16,
            logging_dir='./outputs/logs',
            report_to=['tensorboard'],
            dataloader_num_workers=2,
            remove_unused_columns=False,
            group_by_length=True,
        )
    
    def train(self,
              train_dataset: Dataset,
              eval_dataset: Optional[Dataset] = None,
              resume_from_checkpoint: Optional[str] = None):
        """
        Train the model
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            resume_from_checkpoint: Path to checkpoint to resume from
        """
        if self.model is None:
            self.setup_model()
        
        logger.info(f"Starting training with {len(train_dataset)} examples")
        
        # Create trainer
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.config['model']['max_seq_length'],
            dataset_num_proc=2,
            packing=False,
            args=self.create_training_arguments(),
        )
        
        # Train
        logger.info("Training started...")
        train_result = self.trainer.train(
            resume_from_checkpoint=resume_from_checkpoint
        )
        
        # Save final model
        logger.info("Saving final model...")
        self.save_model("./models/fine-tuned/amharic-final")
        
        # Log metrics
        logger.info("Training completed!")
        logger.info(f"Training loss: {train_result.training_loss:.4f}")
        if train_result.metrics:
            for key, value in train_result.metrics.items():
                logger.info(f"{key}: {value}")
        
        return train_result
    
    def save_model(self, output_dir: str):
        """
        Save the fine-tuned model
        
        Args:
            output_dir: Directory to save model
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        
        # Save configuration
        config_path = output_path / "training_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        logger.info(f"Model saved to {output_path}")
    
    def save_model_gguf(self, output_dir: str, quantization: str = "q4_k_m"):
        """
        Save model in GGUF format for deployment
        
        Args:
            output_dir: Directory to save model
            quantization: Quantization method
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving model in GGUF format with {quantization} quantization...")
        
        # Save as GGUF
        self.model.save_pretrained_gguf(
            str(output_path),
            self.tokenizer,
            quantization_method=quantization
        )
        
        logger.info(f"GGUF model saved to {output_path}")
    
    def push_to_hub(self, repo_name: str, private: bool = True):
        """
        Push model to Hugging Face Hub
        
        Args:
            repo_name: Repository name
            private: Whether to make repository private
        """
        logger.info(f"Pushing model to Hub: {repo_name}")
        
        self.model.push_to_hub(
            repo_name,
            private=private,
            token=os.environ.get("HF_TOKEN")
        )
        
        self.tokenizer.push_to_hub(
            repo_name,
            private=private,
            token=os.environ.get("HF_TOKEN")
        )
        
        logger.info(f"Model pushed to: https://huggingface.co/{repo_name}")


def train_from_config(config_path: str):
    """
    Train model from configuration file
    
    Args:
        config_path: Path to configuration file
    """
    from .data_loader import AmharicDatasetLoader
    from .preprocessor import AmharicPreprocessor
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data
    logger.info("Loading datasets...")
    loader = AmharicDatasetLoader(data_dir=config.get('data_dir', './data'))
    dataset = loader.load_unified_dataset()
    
    # Preprocess
    logger.info("Preprocessing datasets...")
    preprocessor = AmharicPreprocessor(
        tokenizer_name=config.get('model', {}).get('name', 'meta-llama/Llama-3.2-3B')
    )
    dataset = preprocessor.prepare_for_training(
        str(loader.unified_dir / "unified_dataset"),
        template_name=config.get('template', 'alpaca'),
        max_length=config.get('model', {}).get('max_seq_length', 2048)
    )
    
    # Initialize trainer
    trainer = UnslothTrainer(config_path)
    
    # Train
    train_result = trainer.train(
        train_dataset=dataset['train'],
        eval_dataset=dataset.get('test')
    )
    
    return train_result


if __name__ == "__main__":
    # Test trainer
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/training_config.yaml')
    args = parser.parse_args()
    
    train_from_config(args.config)
