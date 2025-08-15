"""
Preprocessing utilities for Amharic text
"""

import re
import unicodedata
import logging
from typing import List, Dict, Optional, Union
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
import langdetect
from tqdm import tqdm

logger = logging.getLogger(__name__)


class AmharicPreprocessor:
    """
    Preprocessor for Amharic text data
    """
    
    def __init__(self, tokenizer_name: str = "meta-llama/Llama-3.2-3B"):
        """
        Initialize preprocessor
        
        Args:
            tokenizer_name: Name of the tokenizer to use
        """
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Amharic Unicode range
        self.amharic_range = (0x1200, 0x137F)
        
        # Common prompt templates
        self.templates = {
            "alpaca": """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}""",
            
            "amharic": """<amh>መመሪያ: {instruction}

ግብዓት: {input}

ውጤት: {output}</amh>""",
            
            "chatml": """<|im_start|>system
You are a helpful assistant that speaks Amharic.<|im_end|>
<|im_start|>user
{instruction}
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>""",
            
            "llama3": """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant that speaks Amharic.<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}
{input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{output}<|eot_id|>"""
        }
        
    def normalize_amharic(self, text: str) -> str:
        """
        Normalize Amharic text
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        # Unicode normalization to NFC form
        text = unicodedata.normalize('NFC', text)
        
        # Remove zero-width characters
        text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def clean_text(self, text: str) -> str:
        """
        Clean text for training
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        # Normalize Amharic
        text = self.normalize_amharic(text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def is_amharic(self, text: str) -> bool:
        """
        Check if text contains Amharic characters
        
        Args:
            text: Input text
            
        Returns:
            True if text contains Amharic
        """
        for char in text:
            if self.amharic_range[0] <= ord(char) <= self.amharic_range[1]:
                return True
        return False
    
    def detect_language(self, text: str) -> str:
        """
        Detect language of text
        
        Args:
            text: Input text
            
        Returns:
            Language code
        """
        try:
            # First check for Amharic characters
            if self.is_amharic(text):
                return 'am'
            
            # Use langdetect for other languages
            return langdetect.detect(text)
        except:
            return 'unknown'
    
    def format_with_template(self, 
                            example: Dict,
                            template_name: str = "alpaca") -> str:
        """
        Format example with prompt template
        
        Args:
            example: Data example with instruction, input, output
            template_name: Name of template to use
            
        Returns:
            Formatted text
        """
        template = self.templates.get(template_name, self.templates["alpaca"])
        
        # Handle missing fields
        instruction = example.get('instruction', '')
        input_text = example.get('input', '')
        output = example.get('output', '')
        
        # Format with template
        formatted = template.format(
            instruction=instruction,
            input=input_text,
            output=output
        )
        
        return formatted
    
    def preprocess_dataset(self,
                          dataset: Union[Dataset, DatasetDict],
                          template_name: str = "alpaca",
                          max_length: int = 2048,
                          clean: bool = True) -> Union[Dataset, DatasetDict]:
        """
        Preprocess dataset for training
        
        Args:
            dataset: Input dataset
            template_name: Template to use for formatting
            max_length: Maximum sequence length
            clean: Whether to clean text
            
        Returns:
            Preprocessed dataset
        """
        logger.info(f"Preprocessing dataset with template: {template_name}")
        
        def process_example(example):
            # Clean text if requested
            if clean:
                for field in ['instruction', 'input', 'output']:
                    if field in example and example[field]:
                        example[field] = self.clean_text(example[field])
            
            # Format with template
            text = self.format_with_template(example, template_name)
            
            # Tokenize
            tokens = self.tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding=False
            )
            
            return {
                'text': text,
                'input_ids': tokens['input_ids'],
                'attention_mask': tokens['attention_mask'],
                'length': len(tokens['input_ids'])
            }
        
        # Process dataset
        if isinstance(dataset, DatasetDict):
            processed = {}
            for split_name, split_data in dataset.items():
                logger.info(f"Processing {split_name} split...")
                processed[split_name] = split_data.map(
                    process_example,
                    desc=f"Processing {split_name}"
                )
            return DatasetDict(processed)
        else:
            return dataset.map(process_example, desc="Processing dataset")
    
    def filter_by_length(self,
                        dataset: Union[Dataset, DatasetDict],
                        min_length: int = 10,
                        max_length: int = 2048) -> Union[Dataset, DatasetDict]:
        """
        Filter dataset by sequence length
        
        Args:
            dataset: Input dataset
            min_length: Minimum sequence length
            max_length: Maximum sequence length
            
        Returns:
            Filtered dataset
        """
        def length_filter(example):
            length = example.get('length', 0)
            return min_length <= length <= max_length
        
        if isinstance(dataset, DatasetDict):
            filtered = {}
            for split_name, split_data in dataset.items():
                original_size = len(split_data)
                filtered[split_name] = split_data.filter(length_filter)
                new_size = len(filtered[split_name])
                logger.info(f"Filtered {split_name}: {original_size} -> {new_size}")
            return DatasetDict(filtered)
        else:
            original_size = len(dataset)
            filtered = dataset.filter(length_filter)
            new_size = len(filtered)
            logger.info(f"Filtered dataset: {original_size} -> {new_size}")
            return filtered
    
    def filter_by_language(self,
                          dataset: Union[Dataset, DatasetDict],
                          target_languages: List[str] = ['am', 'en']) -> Union[Dataset, DatasetDict]:
        """
        Filter dataset by language
        
        Args:
            dataset: Input dataset
            target_languages: List of language codes to keep
            
        Returns:
            Filtered dataset
        """
        def language_filter(example):
            text = example.get('text', '')
            if not text:
                return False
            
            # Check for Amharic
            if 'am' in target_languages and self.is_amharic(text):
                return True
            
            # Check other languages
            detected_lang = self.detect_language(text)
            return detected_lang in target_languages
        
        if isinstance(dataset, DatasetDict):
            filtered = {}
            for split_name, split_data in dataset.items():
                filtered[split_name] = split_data.filter(
                    language_filter,
                    desc=f"Filtering {split_name} by language"
                )
            return DatasetDict(filtered)
        else:
            return dataset.filter(language_filter, desc="Filtering by language")
    
    def balance_dataset(self,
                       dataset: Dataset,
                       max_samples_per_source: Optional[int] = None) -> Dataset:
        """
        Balance dataset by source
        
        Args:
            dataset: Input dataset
            max_samples_per_source: Maximum samples per source
            
        Returns:
            Balanced dataset
        """
        if 'source' not in dataset.column_names:
            logger.warning("No 'source' column found. Returning original dataset.")
            return dataset
        
        # Group by source
        df = dataset.to_pandas()
        source_counts = df['source'].value_counts()
        
        logger.info("Original distribution:")
        for source, count in source_counts.items():
            logger.info(f"  {source}: {count}")
        
        # Balance if specified
        if max_samples_per_source:
            balanced_dfs = []
            for source in source_counts.index:
                source_df = df[df['source'] == source]
                if len(source_df) > max_samples_per_source:
                    source_df = source_df.sample(n=max_samples_per_source, random_state=42)
                balanced_dfs.append(source_df)
            
            df = pd.concat(balanced_dfs, ignore_index=True)
            
            logger.info("Balanced distribution:")
            for source, count in df['source'].value_counts().items():
                logger.info(f"  {source}: {count}")
        
        return Dataset.from_pandas(df)
    
    def prepare_for_training(self,
                            dataset_path: str,
                            template_name: str = "alpaca",
                            max_length: int = 2048,
                            balance: bool = True,
                            filter_languages: bool = True) -> DatasetDict:
        """
        Complete preprocessing pipeline
        
        Args:
            dataset_path: Path to unified dataset
            template_name: Template to use
            max_length: Maximum sequence length
            balance: Whether to balance dataset
            filter_languages: Whether to filter by language
            
        Returns:
            Preprocessed dataset ready for training
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Load dataset
        dataset = DatasetDict.load_from_disk(dataset_path)
        
        # Preprocess with template
        dataset = self.preprocess_dataset(
            dataset,
            template_name=template_name,
            max_length=max_length,
            clean=True
        )
        
        # Filter by length
        dataset = self.filter_by_length(dataset, min_length=10, max_length=max_length)
        
        # Filter by language if requested
        if filter_languages:
            dataset = self.filter_by_language(dataset, target_languages=['am', 'en'])
        
        # Balance training set if requested
        if balance and 'train' in dataset:
            dataset['train'] = self.balance_dataset(
                dataset['train'],
                max_samples_per_source=10000
            )
        
        logger.info("Preprocessing complete!")
        logger.info(f"Final dataset sizes:")
        for split_name, split_data in dataset.items():
            logger.info(f"  {split_name}: {len(split_data):,}")
        
        return dataset


if __name__ == "__main__":
    # Test preprocessor
    preprocessor = AmharicPreprocessor()
    
    # Test normalization
    test_text = "ሰላም፣   እንዴት  ነህ？"
    normalized = preprocessor.normalize_amharic(test_text)
    print(f"Original: {test_text}")
    print(f"Normalized: {normalized}")
    
    # Test language detection
    amharic_text = "ሰላም እንዴት ነህ"
    english_text = "Hello how are you"
    mixed_text = "Hello ሰላም how are you እንዴት ነህ"
    
    print(f"\nLanguage detection:")
    print(f"Amharic: {preprocessor.detect_language(amharic_text)}")
    print(f"English: {preprocessor.detect_language(english_text)}")
    print(f"Mixed: {preprocessor.detect_language(mixed_text)}")
