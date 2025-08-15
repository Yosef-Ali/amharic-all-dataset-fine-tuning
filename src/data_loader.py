"""
Data loader for Amharic datasets
"""

import os
import json
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset, concatenate_datasets
from huggingface_hub import hf_hub_download
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


class AmharicDatasetLoader:
    """
    Unified loader for all Amharic datasets
    """
    
    def __init__(self, data_dir: str = "./data"):
        """
        Initialize the dataset loader
        
        Args:
            data_dir: Directory to save datasets
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.unified_dir = self.data_dir / "unified"
        
        # Create directories
        for dir_path in [self.raw_dir, self.processed_dir, self.unified_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        self.datasets = {}
        
    def download_walia_llm(self) -> List[Dict]:
        """
        Download Walia-LLM instruction dataset
        """
        logger.info("Downloading Walia-LLM dataset...")
        
        try:
            # Try primary source
            dataset = load_dataset("EthioNLP/AmharicQA", split="train")
            
            # Format to instruction format
            formatted_data = []
            for item in dataset:
                formatted_data.append({
                    "instruction": "የሚከተለውን ጥያቄ መልስ",
                    "input": item.get("question", ""),
                    "output": item.get("answer", ""),
                    "source": "walia_llm"
                })
            
            # Save raw data
            save_path = self.raw_dir / "walia_llm.json"
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(formatted_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ Downloaded {len(formatted_data)} Walia-LLM examples")
            return formatted_data
            
        except Exception as e:
            logger.error(f"Failed to download Walia-LLM: {e}")
            
            # Try alternative sources
            alternative_datasets = [
                "EthioNLP/amharic-qa-classification",
                "EthioNLP/ethiopic-qa"
            ]
            
            for alt_dataset in alternative_datasets:
                try:
                    dataset = load_dataset(alt_dataset, split="train")
                    logger.info(f"Using alternative: {alt_dataset}")
                    return self._format_generic_qa(dataset, "walia_llm")
                except:
                    continue
            
            return []
    
    def download_aya_amharic(self) -> List[Dict]:
        """
        Download Cohere AYA Amharic dataset
        """
        logger.info("Downloading Cohere AYA Amharic dataset...")
        
        try:
            # Load full AYA dataset
            aya_dataset = load_dataset(
                "CohereForAI/aya_dataset",
                split="train"
            )
            
            # Filter for Amharic
            amharic_data = aya_dataset.filter(
                lambda x: x.get('language_code', '') == 'am' or 
                         x.get('language', '') == 'amh' or
                         'amharic' in str(x.get('language', '')).lower()
            )
            
            # Format data
            formatted_data = []
            for item in amharic_data:
                formatted_data.append({
                    "instruction": "Complete the following task",
                    "input": item.get('inputs', ''),
                    "output": item.get('targets', ''),
                    "source": "aya_amharic"
                })
            
            # Save raw data
            save_path = self.raw_dir / "aya_amharic.json"
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(formatted_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ Downloaded {len(formatted_data)} AYA Amharic examples")
            return formatted_data
            
        except Exception as e:
            logger.error(f"Failed to download AYA Amharic: {e}")
            
            # Try AYA collection as alternative
            try:
                aya_collection = load_dataset(
                    "CohereForAI/aya_collection",
                    "language_split",
                    split="amh"
                )
                return self._format_generic_qa(aya_collection, "aya_amharic")
            except:
                return []
    
    def download_m2lingual(self) -> List[Dict]:
        """
        Download M2Lingual dataset with Amharic support
        """
        logger.info("Downloading M2Lingual dataset...")
        
        try:
            m2lingual = load_dataset("ServiceNow/m2lingual", split="train")
            
            # Filter for Amharic dialogues
            amharic_dialogues = []
            
            for item in m2lingual:
                # Check if contains Amharic script (U+1200 to U+137F)
                has_amharic = False
                messages = item.get('messages', [])
                
                for message in messages:
                    content = message.get('content', '')
                    if any('\u1200' <= char <= '\u137F' for char in content):
                        has_amharic = True
                        break
                
                if has_amharic:
                    # Format as conversation
                    formatted_dialogue = {
                        "messages": messages,
                        "source": "m2lingual"
                    }
                    amharic_dialogues.append(formatted_dialogue)
            
            # Save raw data
            save_path = self.raw_dir / "m2lingual.json"
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(amharic_dialogues, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ Downloaded {len(amharic_dialogues)} M2Lingual dialogues")
            return amharic_dialogues
            
        except Exception as e:
            logger.error(f"Failed to download M2Lingual: {e}")
            return []
    
    def download_amqa(self) -> List[Dict]:
        """
        Download AmQA dataset
        """
        logger.info("Downloading AmQA dataset...")
        
        try:
            # Try primary source
            amqa = load_dataset("masakhane/afriqa", "amharic", split="train")
            
            # Format data
            formatted_data = []
            for item in amqa:
                formatted_data.append({
                    "instruction": "ጥያቄውን በመሰረት መልስ ስጥ",
                    "input": f"Context: {item.get('context', '')}\nQuestion: {item.get('question', '')}",
                    "output": item.get('answer', ''),
                    "source": "amqa"
                })
            
            # Save raw data
            save_path = self.raw_dir / "amqa.json"
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(formatted_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ Downloaded {len(formatted_data)} AmQA examples")
            return formatted_data
            
        except Exception as e:
            logger.error(f"Failed to download AmQA: {e}")
            
            # Try alternative
            try:
                amqa_alt = load_dataset("masakhane/amharic_qa", split="train")
                return self._format_generic_qa(amqa_alt, "amqa")
            except:
                return []
    
    def download_masakhane_nlu(self) -> List[Dict]:
        """
        Download Masakhane NLU datasets
        """
        logger.info("Downloading Masakhane NLU datasets...")
        
        all_masakhane_data = []
        
        # List of Masakhane datasets to try
        dataset_configs = [
            ("masakhane/masakhanews", "amh", "news_classification"),
            ("masakhane/masakhaner", "amh", "named_entity_recognition"),
            ("masakhane/masakhane-pos", "amh", "part_of_speech"),
            ("masakhane/mafand", "amh", "sentiment_analysis"),
        ]
        
        for dataset_name, config, task_type in dataset_configs:
            try:
                data = load_dataset(dataset_name, config, split="train")
                
                # Format based on task type
                for item in data:
                    if 'text' in item and 'label' in item:
                        formatted_item = {
                            "instruction": f"Perform {task_type}",
                            "input": item['text'],
                            "output": str(item['label']),
                            "source": f"masakhane_{task_type}"
                        }
                        all_masakhane_data.append(formatted_item)
                    elif 'tokens' in item and 'ner_tags' in item:
                        formatted_item = {
                            "instruction": "Extract named entities",
                            "input": " ".join(item['tokens']),
                            "output": str(item['ner_tags']),
                            "source": f"masakhane_{task_type}"
                        }
                        all_masakhane_data.append(formatted_item)
                
                logger.info(f"✓ Downloaded {dataset_name}: {len(data)} examples")
                
            except Exception as e:
                logger.warning(f"Could not download {dataset_name}: {e}")
        
        # Save all Masakhane data
        if all_masakhane_data:
            save_path = self.raw_dir / "masakhane_nlu.json"
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(all_masakhane_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"✓ Total Masakhane NLU examples: {len(all_masakhane_data)}")
        
        return all_masakhane_data
    
    def download_all(self) -> Dict[str, List[Dict]]:
        """
        Download all Amharic datasets
        """
        logger.info("=" * 50)
        logger.info("Downloading all Amharic datasets")
        logger.info("=" * 50)
        
        # Download each dataset
        self.datasets['walia'] = self.download_walia_llm()
        self.datasets['aya'] = self.download_aya_amharic()
        self.datasets['m2lingual'] = self.download_m2lingual()
        self.datasets['amqa'] = self.download_amqa()
        self.datasets['masakhane'] = self.download_masakhane_nlu()
        
        # Summary
        total_examples = sum(len(data) for data in self.datasets.values())
        logger.info("=" * 50)
        logger.info(f"Download complete! Total examples: {total_examples:,}")
        logger.info("=" * 50)
        
        return self.datasets
    
    def create_unified_dataset(self, 
                             train_split: float = 0.9,
                             seed: int = 42) -> DatasetDict:
        """
        Create unified dataset from all sources
        
        Args:
            train_split: Proportion for training set
            seed: Random seed for splitting
        """
        logger.info("Creating unified dataset...")
        
        # Combine all datasets
        all_examples = []
        
        for dataset_name, data in self.datasets.items():
            if data:
                # Convert conversation format to instruction format if needed
                for item in data:
                    if 'messages' in item:
                        # Convert dialogue to instruction format
                        messages = item['messages']
                        if len(messages) >= 2:
                            all_examples.append({
                                "instruction": "Continue the conversation",
                                "input": messages[0].get('content', ''),
                                "output": messages[1].get('content', ''),
                                "source": item.get('source', dataset_name)
                            })
                    else:
                        all_examples.append(item)
        
        # Create Hugging Face dataset
        dataset = Dataset.from_list(all_examples)
        
        # Split into train/validation
        split_dataset = dataset.train_test_split(
            test_size=1-train_split,
            seed=seed
        )
        
        # Save unified dataset
        split_dataset.save_to_disk(str(self.unified_dir / "unified_dataset"))
        
        # Also save as JSON for easy inspection
        for split_name, split_data in split_dataset.items():
            save_path = self.unified_dir / f"{split_name}.json"
            split_data.to_json(save_path, force_ascii=False)
        
        logger.info(f"✓ Unified dataset created:")
        logger.info(f"  - Train: {len(split_dataset['train']):,} examples")
        logger.info(f"  - Validation: {len(split_dataset['test']):,} examples")
        
        return split_dataset
    
    def load_unified_dataset(self) -> DatasetDict:
        """
        Load previously created unified dataset
        """
        dataset_path = self.unified_dir / "unified_dataset"
        if dataset_path.exists():
            return DatasetDict.load_from_disk(str(dataset_path))
        else:
            logger.warning("Unified dataset not found. Creating new one...")
            self.download_all()
            return self.create_unified_dataset()
    
    def _format_generic_qa(self, dataset, source: str) -> List[Dict]:
        """
        Generic formatter for QA datasets
        """
        formatted = []
        for item in dataset:
            formatted.append({
                "instruction": "Answer the question",
                "input": item.get('question', item.get('text', '')),
                "output": item.get('answer', item.get('label', '')),
                "source": source
            })
        return formatted
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about downloaded datasets
        """
        stats = {
            "total_examples": 0,
            "datasets": {}
        }
        
        for name, data in self.datasets.items():
            if data:
                stats["datasets"][name] = len(data)
                stats["total_examples"] += len(data)
        
        return stats


if __name__ == "__main__":
    # Test the loader
    loader = AmharicDatasetLoader(data_dir="./data")
    datasets = loader.download_all()
    unified = loader.create_unified_dataset()
    stats = loader.get_statistics()
    print(json.dumps(stats, indent=2))
