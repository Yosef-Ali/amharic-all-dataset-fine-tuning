"""Tests for AmharicPreprocessor"""

import unittest
import tempfile
import shutil
import os
from unittest.mock import patch, MagicMock
from datasets import Dataset

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessor import AmharicPreprocessor


class TestAmharicPreprocessor(unittest.TestCase):
    """Test cases for AmharicPreprocessor"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.preprocessor = AmharicPreprocessor()
    
    def test_normalize_amharic(self):
        """Test Amharic text normalization"""
        # Test basic normalization
        text = "ሰላም   ዓለም"
        normalized = self.preprocessor.normalize_amharic(text)
        self.assertEqual(normalized, "ሰላም ዓለም")
        
        # Test empty text
        self.assertEqual(self.preprocessor.normalize_amharic(""), "")
        
        # Test None
        self.assertEqual(self.preprocessor.normalize_amharic(None), "")
        
        # Test text with multiple spaces
        text = "ሰላም     ዓለም    !"
        normalized = self.preprocessor.normalize_amharic(text)
        self.assertEqual(normalized, "ሰላም ዓለም !")
    
    def test_clean_text(self):
        """Test text cleaning"""
        # Test basic cleaning
        text = "  ሰላም ዓለም  \n\t"
        cleaned = self.preprocessor.clean_text(text)
        self.assertEqual(cleaned, "ሰላም ዓለም")
        
        # Test removing extra whitespace
        text = "ሰላም    ዓለም"
        cleaned = self.preprocessor.clean_text(text)
        self.assertEqual(cleaned, "ሰላም ዓለም")
        
        # Test empty text
        self.assertEqual(self.preprocessor.clean_text(""), "")
        
        # Test None
        self.assertEqual(self.preprocessor.clean_text(None), "")
    
    def test_is_amharic(self):
        """Test Amharic text detection"""
        # Test Amharic text
        self.assertTrue(self.preprocessor.is_amharic("ሰላም ዓለም"))
        
        # Test English text
        self.assertFalse(self.preprocessor.is_amharic("Hello world"))
        
        # Test mixed text
        self.assertTrue(self.preprocessor.is_amharic("Hello ሰላም world"))
        
        # Test empty text
        self.assertFalse(self.preprocessor.is_amharic(""))
        
        # Test None
        self.assertFalse(self.preprocessor.is_amharic(None))
        
        # Test text with only punctuation
        self.assertFalse(self.preprocessor.is_amharic("!@#$%"))
    
    def test_detect_language(self):
        """Test language detection"""
        # Test Amharic text
        lang = self.preprocessor.detect_language("ሰላም ዓለም እንዴት ነህ?")
        self.assertEqual(lang, "amh")
        
        # Test English text
        lang = self.preprocessor.detect_language("Hello world how are you?")
        self.assertEqual(lang, "en")
        
        # Test short text (should return 'unknown')
        lang = self.preprocessor.detect_language("Hi")
        self.assertEqual(lang, "unknown")
        
        # Test empty text
        lang = self.preprocessor.detect_language("")
        self.assertEqual(lang, "unknown")
    
    def test_format_with_template(self):
        """Test template formatting"""
        # Test Alpaca template
        instruction = "Translate this text"
        input_text = "Hello"
        output = "ሰላም"
        
        formatted = self.preprocessor.format_with_template(
            instruction, input_text, output, template="alpaca"
        )
        
        expected = (
            "### Instruction:\n"
            "Translate this text\n\n"
            "### Input:\n"
            "Hello\n\n"
            "### Response:\n"
            "ሰላም"
        )
        self.assertEqual(formatted, expected)
        
        # Test without input
        formatted = self.preprocessor.format_with_template(
            instruction, "", output, template="alpaca"
        )
        
        expected = (
            "### Instruction:\n"
            "Translate this text\n\n"
            "### Response:\n"
            "ሰላም"
        )
        self.assertEqual(formatted, expected)
        
        # Test ChatML template
        formatted = self.preprocessor.format_with_template(
            instruction, input_text, output, template="chatml"
        )
        
        expected = (
            "<|im_start|>system\n"
            "You are a helpful assistant.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Translate this text\n"
            "Hello\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "ሰላም\n"
            "<|im_end|>"
        )
        self.assertEqual(formatted, expected)
    
    def test_preprocess_dataset(self):
        """Test dataset preprocessing"""
        # Create mock dataset
        data = {
            'instruction': ['Translate', 'Summarize'],
            'input': ['Hello', 'This is a long text'],
            'output': ['ሰላም', 'ማጠቃለያ']
        }
        dataset = Dataset.from_dict(data)
        
        # Preprocess dataset
        processed = self.preprocessor.preprocess_dataset(
            dataset,
            instruction_column='instruction',
            input_column='input',
            output_column='output',
            template='alpaca'
        )
        
        # Check that 'text' column was added
        self.assertIn('text', processed.column_names)
        self.assertEqual(len(processed), 2)
        
        # Check first example
        first_text = processed[0]['text']
        self.assertIn('### Instruction:', first_text)
        self.assertIn('Translate', first_text)
        self.assertIn('### Input:', first_text)
        self.assertIn('Hello', first_text)
        self.assertIn('### Response:', first_text)
        self.assertIn('ሰላም', first_text)
    
    def test_filter_by_length(self):
        """Test filtering by text length"""
        # Create mock dataset
        data = {
            'text': ['Short', 'This is a medium length text', 'This is a very long text that should be filtered out because it exceeds the maximum length']
        }
        dataset = Dataset.from_dict(data)
        
        # Filter by length
        filtered = self.preprocessor.filter_by_length(
            dataset,
            text_column='text',
            min_length=5,
            max_length=50
        )
        
        # Should keep only the medium length text
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]['text'], 'This is a medium length text')
    
    def test_filter_by_language(self):
        """Test filtering by language"""
        # Create mock dataset
        data = {
            'text': ['ሰላም ዓለም', 'Hello world', 'ሰላም world mixed']
        }
        dataset = Dataset.from_dict(data)
        
        # Filter for Amharic
        filtered = self.preprocessor.filter_by_language(
            dataset,
            text_column='text',
            target_language='amh'
        )
        
        # Should keep Amharic and mixed text
        self.assertEqual(len(filtered), 2)
        texts = [item['text'] for item in filtered]
        self.assertIn('ሰላም ዓለም', texts)
        self.assertIn('ሰላም world mixed', texts)
    
    def test_balance_dataset(self):
        """Test dataset balancing"""
        # Create imbalanced dataset
        data = {
            'text': ['text1', 'text2', 'text3', 'text4', 'text5'],
            'category': ['A', 'A', 'A', 'B', 'B']
        }
        dataset = Dataset.from_dict(data)
        
        # Balance dataset
        balanced = self.preprocessor.balance_dataset(
            dataset,
            category_column='category',
            max_samples_per_category=2
        )
        
        # Should have at most 2 samples per category
        self.assertLessEqual(len(balanced), 4)
        
        # Check category distribution
        categories = [item['category'] for item in balanced]
        category_counts = {cat: categories.count(cat) for cat in set(categories)}
        
        for count in category_counts.values():
            self.assertLessEqual(count, 2)
    
    def test_prepare_for_training(self):
        """Test preparing dataset for training"""
        # Create mock dataset
        data = {
            'instruction': ['Task 1', 'Task 2'],
            'input': ['Input 1', 'Input 2'],
            'output': ['Output 1', 'Output 2']
        }
        dataset = Dataset.from_dict(data)
        
        # Prepare for training
        prepared = self.preprocessor.prepare_for_training(
            dataset,
            instruction_column='instruction',
            input_column='input',
            output_column='output',
            template='alpaca',
            train_split=0.8
        )
        
        # Should return train and validation splits
        self.assertIn('train', prepared)
        self.assertIn('validation', prepared)
        
        # Check that both splits have 'text' column
        self.assertIn('text', prepared['train'].column_names)
        self.assertIn('text', prepared['validation'].column_names)
        
        # Total samples should equal original
        total_samples = len(prepared['train']) + len(prepared['validation'])
        self.assertEqual(total_samples, len(dataset))
    
    def test_get_preprocessing_stats(self):
        """Test getting preprocessing statistics"""
        # Create mock dataset
        data = {
            'text': ['ሰላም ዓለም', 'Hello world', 'Short', 'This is a longer text with more words']
        }
        dataset = Dataset.from_dict(data)
        
        stats = self.preprocessor.get_preprocessing_stats(dataset, text_column='text')
        
        # Check that stats are returned
        self.assertIn('total_samples', stats)
        self.assertIn('avg_length', stats)
        self.assertIn('min_length', stats)
        self.assertIn('max_length', stats)
        self.assertIn('language_distribution', stats)
        
        self.assertEqual(stats['total_samples'], 4)
        self.assertGreater(stats['avg_length'], 0)
        self.assertGreaterEqual(stats['min_length'], 0)
        self.assertGreater(stats['max_length'], stats['min_length'])
        self.assertIsInstance(stats['language_distribution'], dict)


class TestAmharicPreprocessorIntegration(unittest.TestCase):
    """Integration tests for AmharicPreprocessor"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.preprocessor = AmharicPreprocessor()
    
    def test_full_preprocessing_pipeline(self):
        """Test full preprocessing pipeline"""
        # Create a realistic dataset
        data = {
            'instruction': [
                'በአማርኛ ተርጉም',
                'Translate to English',
                'ማጠቃለያ ስጥ',
                'Summarize this text'
            ],
            'input': [
                'Hello world',
                'ሰላም ዓለም',
                'ይህ ረጅም ጽሑፍ ነው። በርካታ ዓረፍተ ነገሮች አሉት።',
                'This is a long text. It has multiple sentences.'
            ],
            'output': [
                'ሰላም ዓለም',
                'Hello world',
                'ረጅም ጽሑፍ',
                'Long text'
            ]
        }
        dataset = Dataset.from_dict(data)
        
        # Run full preprocessing pipeline
        result = self.preprocessor.prepare_for_training(
            dataset,
            instruction_column='instruction',
            input_column='input',
            output_column='output',
            template='alpaca',
            clean_text=True,
            filter_language='amh',
            min_length=10,
            max_length=1000,
            train_split=0.75
        )
        
        # Check results
        self.assertIn('train', result)
        self.assertIn('validation', result)
        
        # Check that filtering worked (should have fewer samples)
        total_processed = len(result['train']) + len(result['validation'])
        self.assertLessEqual(total_processed, len(dataset))
        
        # Check that all processed samples have required format
        for split in ['train', 'validation']:
            for sample in result[split]:
                self.assertIn('text', sample)
                text = sample['text']
                self.assertIn('### Instruction:', text)
                self.assertIn('### Response:', text)


if __name__ == '__main__':
    unittest.main()