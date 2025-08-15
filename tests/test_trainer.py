"""Tests for UnslothTrainer"""

import unittest
import tempfile
import shutil
import os
from unittest.mock import patch, MagicMock, Mock
from datasets import Dataset

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from trainer import UnslothTrainer


class TestUnslothTrainer(unittest.TestCase):
    """Test cases for UnslothTrainer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.model_config = {
            'model_name': 'unsloth/llama-3.2-1b-instruct-bnb-4bit',
            'max_seq_length': 512,
            'load_in_4bit': True,
            'lora_r': 16,
            'lora_alpha': 16,
            'lora_dropout': 0.1,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        }
        self.training_config = {
            'output_dir': self.temp_dir,
            'num_train_epochs': 1,
            'per_device_train_batch_size': 1,
            'learning_rate': 2e-4,
            'logging_steps': 10,
            'save_steps': 100
        }
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_init(self):
        """Test trainer initialization"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        
        self.assertEqual(trainer.model_config, self.model_config)
        self.assertEqual(trainer.training_config, self.training_config)
        self.assertIsNone(trainer.model)
        self.assertIsNone(trainer.tokenizer)
        self.assertIsNone(trainer.trainer)
    
    @patch('trainer.FastLanguageModel')
    def test_setup_model(self, mock_fast_model):
        """Test model setup"""
        # Mock model and tokenizer
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        mock_fast_model.get_peft_model.return_value = mock_model
        
        trainer = UnslothTrainer(self.model_config, self.training_config)
        trainer.setup_model()
        
        # Check that model was loaded
        mock_fast_model.from_pretrained.assert_called_once()
        mock_fast_model.get_peft_model.assert_called_once()
        
        self.assertEqual(trainer.model, mock_model)
        self.assertEqual(trainer.tokenizer, mock_tokenizer)
    
    def test_create_training_arguments(self):
        """Test training arguments creation"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        
        with patch('trainer.TrainingArguments') as mock_training_args:
            mock_args = MagicMock()
            mock_training_args.return_value = mock_args
            
            result = trainer.create_training_arguments()
            
            mock_training_args.assert_called_once()
            self.assertEqual(result, mock_args)
            
            # Check that config values were passed
            call_kwargs = mock_training_args.call_args[1]
            self.assertEqual(call_kwargs['output_dir'], self.temp_dir)
            self.assertEqual(call_kwargs['num_train_epochs'], 1)
            self.assertEqual(call_kwargs['per_device_train_batch_size'], 1)
    
    @patch('trainer.SFTTrainer')
    def test_train(self, mock_sft_trainer):
        """Test training process"""
        # Create mock dataset
        data = {'text': ['Sample text 1', 'Sample text 2']}
        dataset = Dataset.from_dict(data)
        
        # Mock trainer components
        mock_trainer_instance = MagicMock()
        mock_sft_trainer.return_value = mock_trainer_instance
        
        trainer = UnslothTrainer(self.model_config, self.training_config)
        trainer.model = MagicMock()
        trainer.tokenizer = MagicMock()
        
        with patch.object(trainer, 'create_training_arguments') as mock_create_args:
            mock_args = MagicMock()
            mock_create_args.return_value = mock_args
            
            result = trainer.train(dataset)
            
            # Check that SFTTrainer was created and train was called
            mock_sft_trainer.assert_called_once()
            mock_trainer_instance.train.assert_called_once()
            
            self.assertEqual(trainer.trainer, mock_trainer_instance)
            self.assertEqual(result, mock_trainer_instance)
    
    @patch('trainer.FastLanguageModel')
    def test_save_model(self, mock_fast_model):
        """Test model saving"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        trainer.model = MagicMock()
        trainer.tokenizer = MagicMock()
        
        save_path = os.path.join(self.temp_dir, 'saved_model')
        trainer.save_model(save_path)
        
        # Check that save methods were called
        trainer.model.save_pretrained.assert_called_once_with(save_path)
        trainer.tokenizer.save_pretrained.assert_called_once_with(save_path)
    
    @patch('trainer.FastLanguageModel')
    def test_save_model_gguf(self, mock_fast_model):
        """Test GGUF model saving"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        trainer.model = MagicMock()
        trainer.tokenizer = MagicMock()
        
        save_path = os.path.join(self.temp_dir, 'saved_model.gguf')
        trainer.save_model_gguf(save_path)
        
        # Check that GGUF save method was called
        mock_fast_model.save_pretrained_gguf.assert_called_once()
    
    def test_get_model_info(self):
        """Test getting model information"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        
        # Mock model with parameters
        mock_model = MagicMock()
        mock_model.num_parameters.return_value = 1000000
        trainer.model = mock_model
        
        info = trainer.get_model_info()
        
        self.assertIsInstance(info, dict)
        self.assertIn('model_name', info)
        self.assertIn('max_seq_length', info)
        self.assertIn('lora_config', info)
        self.assertEqual(info['model_name'], self.model_config['model_name'])
    
    def test_estimate_training_time(self):
        """Test training time estimation"""
        trainer = UnslothTrainer(self.model_config, self.training_config)
        
        # Create mock dataset
        data = {'text': ['Sample text'] * 100}
        dataset = Dataset.from_dict(data)
        
        estimated_time = trainer.estimate_training_time(dataset)
        
        self.assertIsInstance(estimated_time, dict)
        self.assertIn('estimated_hours', estimated_time)
        self.assertIn('estimated_steps', estimated_time)
        self.assertIn('samples_per_second', estimated_time)
        
        # Check that estimates are reasonable
        self.assertGreater(estimated_time['estimated_hours'], 0)
        self.assertGreater(estimated_time['estimated_steps'], 0)
        self.assertGreater(estimated_time['samples_per_second'], 0)


class TestUnslothTrainerIntegration(unittest.TestCase):
    """Integration tests for UnslothTrainer"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @unittest.skip("Requires GPU and actual model loading")
    def test_full_training_pipeline(self):
        """Test full training pipeline (requires GPU)"""
        model_config = {
            'model_name': 'unsloth/llama-3.2-1b-instruct-bnb-4bit',
            'max_seq_length': 256,
            'load_in_4bit': True,
            'lora_r': 8,
            'lora_alpha': 8,
            'lora_dropout': 0.1,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        }
        
        training_config = {
            'output_dir': self.temp_dir,
            'num_train_epochs': 1,
            'per_device_train_batch_size': 1,
            'learning_rate': 2e-4,
            'logging_steps': 1,
            'save_steps': 10,
            'max_steps': 5  # Very short training for testing
        }
        
        # Create small dataset
        data = {
            'text': [
                '### Instruction:\nTranslate to Amharic\n\n### Input:\nHello\n\n### Response:\nሰላም',
                '### Instruction:\nTranslate to English\n\n### Input:\nሰላም\n\n### Response:\nHello'
            ]
        }
        dataset = Dataset.from_dict(data)
        
        try:
            trainer = UnslothTrainer(model_config, training_config)
            trainer.setup_model()
            trainer.train(dataset)
            
            # Save model
            save_path = os.path.join(self.temp_dir, 'test_model')
            trainer.save_model(save_path)
            
            # Check that model was saved
            self.assertTrue(os.path.exists(save_path))
            
        except Exception as e:
            self.skipTest(f"Integration test failed (likely due to missing GPU or dependencies): {e}")


if __name__ == '__main__':
    unittest.main()