"""Tests for AmharicDatasetLoader"""

import unittest
import tempfile
import shutil
import os
from unittest.mock import patch, MagicMock
from pathlib import Path

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import AmharicDatasetLoader


class TestAmharicDatasetLoader(unittest.TestCase):
    """Test cases for AmharicDatasetLoader"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.loader = AmharicDatasetLoader(data_dir=self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_init(self):
        """Test initialization"""
        self.assertEqual(self.loader.data_dir, self.temp_dir)
        self.assertTrue(os.path.exists(self.temp_dir))
    
    def test_init_creates_directory(self):
        """Test that initialization creates data directory if it doesn't exist"""
        new_dir = os.path.join(self.temp_dir, 'new_data_dir')
        loader = AmharicDatasetLoader(data_dir=new_dir)
        self.assertTrue(os.path.exists(new_dir))
    
    @patch('data_loader.load_dataset')
    def test_download_walia_llm(self, mock_load_dataset):
        """Test downloading Walia-LLM dataset"""
        # Mock dataset
        mock_dataset = MagicMock()
        mock_dataset.save_to_disk = MagicMock()
        mock_load_dataset.return_value = mock_dataset
        
        result = self.loader.download_walia_llm()
        
        mock_load_dataset.assert_called_once_with(
            "Walia-LLM/Walia",
            split="train",
            cache_dir=os.path.join(self.temp_dir, "cache")
        )
        self.assertEqual(result, mock_dataset)
    
    @patch('data_loader.load_dataset')
    def test_download_aya_amharic(self, mock_load_dataset):
        """Test downloading AYA Amharic dataset"""
        mock_dataset = MagicMock()
        mock_dataset.filter = MagicMock(return_value=mock_dataset)
        mock_dataset.save_to_disk = MagicMock()
        mock_load_dataset.return_value = mock_dataset
        
        result = self.loader.download_aya_amharic()
        
        mock_load_dataset.assert_called_once_with(
            "CohereForAI/aya_dataset",
            split="train",
            cache_dir=os.path.join(self.temp_dir, "cache")
        )
        mock_dataset.filter.assert_called_once()
        self.assertEqual(result, mock_dataset)
    
    @patch('data_loader.load_dataset')
    def test_download_m2lingual(self, mock_load_dataset):
        """Test downloading M2Lingual dataset"""
        mock_dataset = MagicMock()
        mock_dataset.filter = MagicMock(return_value=mock_dataset)
        mock_dataset.save_to_disk = MagicMock()
        mock_load_dataset.return_value = mock_dataset
        
        result = self.loader.download_m2lingual()
        
        mock_load_dataset.assert_called_once_with(
            "M2Lingual/M2Lingual",
            split="train",
            cache_dir=os.path.join(self.temp_dir, "cache")
        )
        mock_dataset.filter.assert_called_once()
        self.assertEqual(result, mock_dataset)
    
    @patch('data_loader.load_dataset')
    def test_download_amqa(self, mock_load_dataset):
        """Test downloading AmQA dataset"""
        mock_dataset = MagicMock()
        mock_dataset.save_to_disk = MagicMock()
        mock_load_dataset.return_value = mock_dataset
        
        result = self.loader.download_amqa()
        
        mock_load_dataset.assert_called_once_with(
            "amharic-llm/amharic-qa",
            split="train",
            cache_dir=os.path.join(self.temp_dir, "cache")
        )
        self.assertEqual(result, mock_dataset)
    
    @patch('data_loader.load_dataset')
    def test_download_masakhane_nlu(self, mock_load_dataset):
        """Test downloading Masakhane NLU dataset"""
        mock_dataset = MagicMock()
        mock_dataset.save_to_disk = MagicMock()
        mock_load_dataset.return_value = mock_dataset
        
        result = self.loader.download_masakhane_nlu()
        
        mock_load_dataset.assert_called_once_with(
            "masakhane/masakhane-ner",
            "amh",
            split="train",
            cache_dir=os.path.join(self.temp_dir, "cache")
        )
        self.assertEqual(result, mock_dataset)
    
    @patch.object(AmharicDatasetLoader, 'download_walia_llm')
    @patch.object(AmharicDatasetLoader, 'download_aya_amharic')
    @patch.object(AmharicDatasetLoader, 'download_m2lingual')
    @patch.object(AmharicDatasetLoader, 'download_amqa')
    @patch.object(AmharicDatasetLoader, 'download_masakhane_nlu')
    def test_download_all_datasets(self, mock_masakhane, mock_amqa, mock_m2lingual, mock_aya, mock_walia):
        """Test downloading all datasets"""
        # Mock datasets
        mock_datasets = [MagicMock() for _ in range(5)]
        mock_walia.return_value = mock_datasets[0]
        mock_aya.return_value = mock_datasets[1]
        mock_m2lingual.return_value = mock_datasets[2]
        mock_amqa.return_value = mock_datasets[3]
        mock_masakhane.return_value = mock_datasets[4]
        
        datasets = self.loader.download_all_datasets()
        
        # Check that all download methods were called
        mock_walia.assert_called_once()
        mock_aya.assert_called_once()
        mock_m2lingual.assert_called_once()
        mock_amqa.assert_called_once()
        mock_masakhane.assert_called_once()
        
        # Check returned datasets
        expected_keys = ['walia_llm', 'aya_amharic', 'm2lingual', 'amqa', 'masakhane_nlu']
        self.assertEqual(set(datasets.keys()), set(expected_keys))
    
    @patch.object(AmharicDatasetLoader, 'download_all_datasets')
    @patch('data_loader.concatenate_datasets')
    def test_create_unified_dataset(self, mock_concatenate, mock_download_all):
        """Test creating unified dataset"""
        # Mock datasets
        mock_datasets = {
            'walia_llm': MagicMock(),
            'aya_amharic': MagicMock(),
            'm2lingual': MagicMock(),
            'amqa': MagicMock(),
            'masakhane_nlu': MagicMock()
        }
        mock_download_all.return_value = mock_datasets
        
        mock_unified = MagicMock()
        mock_concatenate.return_value = mock_unified
        
        result = self.loader.create_unified_dataset()
        
        mock_download_all.assert_called_once()
        mock_concatenate.assert_called_once()
        self.assertEqual(result, mock_unified)
    
    def test_get_dataset_info(self):
        """Test getting dataset information"""
        info = self.loader.get_dataset_info()
        
        self.assertIsInstance(info, dict)
        expected_datasets = ['walia_llm', 'aya_amharic', 'm2lingual', 'amqa', 'masakhane_nlu']
        
        for dataset in expected_datasets:
            self.assertIn(dataset, info)
            self.assertIn('description', info[dataset])
            self.assertIn('source', info[dataset])
            self.assertIn('language', info[dataset])
    
    def test_is_amharic_text(self):
        """Test Amharic text detection"""
        # Test Amharic text
        amharic_text = "ሰላም ዓለም"
        self.assertTrue(self.loader._is_amharic_text(amharic_text))
        
        # Test English text
        english_text = "Hello world"
        self.assertFalse(self.loader._is_amharic_text(english_text))
        
        # Test mixed text (should return True if contains Amharic)
        mixed_text = "Hello ሰላም world"
        self.assertTrue(self.loader._is_amharic_text(mixed_text))
        
        # Test empty text
        self.assertFalse(self.loader._is_amharic_text(""))
        
        # Test None
        self.assertFalse(self.loader._is_amharic_text(None))


class TestAmharicDatasetLoaderIntegration(unittest.TestCase):
    """Integration tests for AmharicDatasetLoader"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.loader = AmharicDatasetLoader(data_dir=self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @unittest.skip("Requires internet connection and actual datasets")
    def test_real_dataset_download(self):
        """Test downloading a real dataset (requires internet)"""
        try:
            dataset = self.loader.download_walia_llm()
            self.assertIsNotNone(dataset)
            self.assertGreater(len(dataset), 0)
        except Exception as e:
            self.skipTest(f"Could not download dataset: {e}")


if __name__ == '__main__':
    unittest.main()