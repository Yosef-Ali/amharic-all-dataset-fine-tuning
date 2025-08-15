"""Evaluation utilities for Amharic LLM"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path

import torch
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from unsloth import FastLanguageModel
import evaluate
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sacrebleu import BLEU

logger = logging.getLogger(__name__)


class AmharicLLMEvaluator:
    """Evaluator for Amharic LLM models"""
    
    def __init__(self, model_path: str, max_seq_length: int = 2048):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to the model
            max_seq_length: Maximum sequence length
        """
        self.model_path = model_path
        self.max_seq_length = max_seq_length
        self.model = None
        self.tokenizer = None
        
        # Initialize metrics
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.bleu = BLEU()
        
        self._load_model()
    
    def _load_model(self):
        """Load model and tokenizer"""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            # Try loading with Unsloth first
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=self.max_seq_length,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(self.model)
            logger.info("Model loaded with Unsloth optimization")
        except Exception as e:
            logger.warning(f"Failed to load with Unsloth: {e}")
            logger.info("Falling back to standard transformers loading...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_response(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """Generate response for a given prompt"""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length - max_new_tokens
        )
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def calculate_perplexity(self, texts: List[str], batch_size: int = 8) -> float:
        """Calculate perplexity on a list of texts"""
        total_loss = 0.0
        total_tokens = 0
        
        self.model.eval()
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_seq_length
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                
                # Calculate number of tokens (excluding padding)
                num_tokens = (inputs['attention_mask'] == 1).sum().item()
                
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def calculate_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate ROUGE scores"""
        rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
            rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.mean(rouge_scores['rouge1']),
            'rouge2': np.mean(rouge_scores['rouge2']),
            'rougeL': np.mean(rouge_scores['rougeL'])
        }
    
    def calculate_bleu_score(self, predictions: List[str], references: List[List[str]]) -> float:
        """Calculate BLEU score"""
        # Convert single references to list format if needed
        if isinstance(references[0], str):
            references = [[ref] for ref in references]
        
        bleu_score = self.bleu.corpus_score(predictions, references)
        return bleu_score.score
    
    def calculate_bert_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BERTScore"""
        try:
            P, R, F1 = bert_score(predictions, references, lang='en', verbose=False)
            return {
                'bert_precision': P.mean().item(),
                'bert_recall': R.mean().item(),
                'bert_f1': F1.mean().item()
            }
        except Exception as e:
            logger.warning(f"BERTScore calculation failed: {e}")
            return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}
    
    def evaluate_qa_dataset(self, dataset: Dataset, sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Evaluate on QA dataset"""
        logger.info("Evaluating on QA dataset...")
        
        if sample_size and len(dataset) > sample_size:
            dataset = dataset.shuffle(seed=42).select(range(sample_size))
        
        predictions = []
        references = []
        
        for i, example in enumerate(dataset):
            if i % 100 == 0:
                logger.info(f"Processing example {i}/{len(dataset)}")
            
            # Format prompt
            instruction = example.get('instruction', example.get('question', ''))
            input_text = example.get('input', example.get('context', ''))
            reference = example.get('output', example.get('answer', ''))
            
            prompt = self._format_prompt(instruction, input_text)
            prediction = self.generate_response(prompt, max_new_tokens=256, temperature=0.1)
            
            predictions.append(prediction)
            references.append(reference)
        
        # Calculate metrics
        metrics = {}
        
        # ROUGE scores
        rouge_scores = self.calculate_rouge_scores(predictions, references)
        metrics.update(rouge_scores)
        
        # BLEU score
        bleu_score = self.calculate_bleu_score(predictions, references)
        metrics['bleu'] = bleu_score
        
        # BERTScore
        bert_scores = self.calculate_bert_score(predictions, references)
        metrics.update(bert_scores)
        
        # Exact match
        exact_matches = [pred.strip().lower() == ref.strip().lower() for pred, ref in zip(predictions, references)]
        metrics['exact_match'] = np.mean(exact_matches)
        
        # Average length
        metrics['avg_prediction_length'] = np.mean([len(pred.split()) for pred in predictions])
        metrics['avg_reference_length'] = np.mean([len(ref.split()) for ref in references])
        
        return {
            'metrics': metrics,
            'predictions': predictions,
            'references': references
        }
    
    def evaluate_instruction_following(self, dataset: Dataset, sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Evaluate instruction following capability"""
        logger.info("Evaluating instruction following...")
        
        if sample_size and len(dataset) > sample_size:
            dataset = dataset.shuffle(seed=42).select(range(sample_size))
        
        predictions = []
        references = []
        instruction_types = []
        
        for i, example in enumerate(dataset):
            if i % 100 == 0:
                logger.info(f"Processing example {i}/{len(dataset)}")
            
            instruction = example.get('instruction', '')
            input_text = example.get('input', '')
            reference = example.get('output', '')
            
            prompt = self._format_prompt(instruction, input_text)
            prediction = self.generate_response(prompt, max_new_tokens=512, temperature=0.3)
            
            predictions.append(prediction)
            references.append(reference)
            
            # Categorize instruction type
            instruction_type = self._categorize_instruction(instruction)
            instruction_types.append(instruction_type)
        
        # Calculate overall metrics
        metrics = {}
        
        rouge_scores = self.calculate_rouge_scores(predictions, references)
        metrics.update(rouge_scores)
        
        bleu_score = self.calculate_bleu_score(predictions, references)
        metrics['bleu'] = bleu_score
        
        # Calculate metrics by instruction type
        type_metrics = {}
        unique_types = set(instruction_types)
        
        for inst_type in unique_types:
            type_indices = [i for i, t in enumerate(instruction_types) if t == inst_type]
            type_predictions = [predictions[i] for i in type_indices]
            type_references = [references[i] for i in type_indices]
            
            if type_predictions:
                type_rouge = self.calculate_rouge_scores(type_predictions, type_references)
                type_bleu = self.calculate_bleu_score(type_predictions, type_references)
                
                type_metrics[inst_type] = {
                    'count': len(type_predictions),
                    'rouge1': type_rouge['rouge1'],
                    'rouge2': type_rouge['rouge2'],
                    'rougeL': type_rouge['rougeL'],
                    'bleu': type_bleu
                }
        
        return {
            'metrics': metrics,
            'type_metrics': type_metrics,
            'predictions': predictions,
            'references': references,
            'instruction_types': instruction_types
        }
    
    def evaluate_language_modeling(self, dataset: Dataset, sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Evaluate language modeling capability"""
        logger.info("Evaluating language modeling...")
        
        if sample_size and len(dataset) > sample_size:
            dataset = dataset.shuffle(seed=42).select(range(sample_size))
        
        texts = [example.get('text', '') for example in dataset if example.get('text', '').strip()]
        
        if not texts:
            logger.warning("No valid texts found for language modeling evaluation")
            return {'metrics': {'perplexity': float('inf')}}
        
        perplexity = self.calculate_perplexity(texts)
        
        return {
            'metrics': {
                'perplexity': perplexity,
                'num_samples': len(texts)
            }
        }
    
    def _format_prompt(self, instruction: str, input_text: str = "") -> str:
        """Format prompt using Alpaca template"""
        prompt = f"### Instruction:\n{instruction}\n\n"
        if input_text.strip():
            prompt += f"### Input:\n{input_text}\n\n"
        prompt += "### Response:\n"
        return prompt
    
    def _categorize_instruction(self, instruction: str) -> str:
        """Categorize instruction type"""
        instruction_lower = instruction.lower()
        
        if any(word in instruction_lower for word in ['translate', 'ትርጉም', 'አስተርጉም']):
            return 'translation'
        elif any(word in instruction_lower for word in ['summarize', 'summary', 'ማጠቃለያ']):
            return 'summarization'
        elif any(word in instruction_lower for word in ['question', 'answer', 'ጥያቄ', 'መልስ']):
            return 'qa'
        elif any(word in instruction_lower for word in ['write', 'create', 'generate', 'ጻፍ', 'ፍጠር']):
            return 'generation'
        elif any(word in instruction_lower for word in ['explain', 'describe', 'ግለጽ', 'አብራራ']):
            return 'explanation'
        else:
            return 'other'
    
    def run_comprehensive_evaluation(
        self,
        qa_dataset: Optional[Dataset] = None,
        instruction_dataset: Optional[Dataset] = None,
        lm_dataset: Optional[Dataset] = None,
        sample_size: Optional[int] = 1000,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run comprehensive evaluation"""
        logger.info("Starting comprehensive evaluation...")
        
        results = {}
        
        # QA evaluation
        if qa_dataset is not None:
            logger.info("Running QA evaluation...")
            qa_results = self.evaluate_qa_dataset(qa_dataset, sample_size)
            results['qa'] = qa_results
        
        # Instruction following evaluation
        if instruction_dataset is not None:
            logger.info("Running instruction following evaluation...")
            inst_results = self.evaluate_instruction_following(instruction_dataset, sample_size)
            results['instruction_following'] = inst_results
        
        # Language modeling evaluation
        if lm_dataset is not None:
            logger.info("Running language modeling evaluation...")
            lm_results = self.evaluate_language_modeling(lm_dataset, sample_size)
            results['language_modeling'] = lm_results
        
        # Save results if output directory is provided
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
            # Save detailed results
            with open(os.path.join(output_dir, 'evaluation_results.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            # Save summary metrics
            summary = self._create_evaluation_summary(results)
            with open(os.path.join(output_dir, 'evaluation_summary.json'), 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Evaluation results saved to {output_dir}")
        
        return results
    
    def _create_evaluation_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Create evaluation summary"""
        summary = {
            'model_path': self.model_path,
            'evaluation_date': str(torch.datetime.now()),
            'metrics': {}
        }
        
        for task, task_results in results.items():
            if 'metrics' in task_results:
                summary['metrics'][task] = task_results['metrics']
        
        return summary


def evaluate_model_from_config(config_path: str, model_path: str, output_dir: str):
    """Evaluate model using configuration file"""
    import yaml
    from data_loader import AmharicDatasetLoader
    
    # Load configuration
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Initialize evaluator
    evaluator = AmharicLLMEvaluator(model_path)
    
    # Load datasets
    data_loader = AmharicDatasetLoader()
    
    # Load evaluation datasets based on config
    datasets = {}
    if config.get('evaluate_qa', True):
        try:
            datasets['qa'] = data_loader.download_amqa()
        except Exception as e:
            logger.warning(f"Failed to load QA dataset: {e}")
    
    if config.get('evaluate_instruction_following', True):
        try:
            datasets['instruction'] = data_loader.download_walia_llm()
        except Exception as e:
            logger.warning(f"Failed to load instruction dataset: {e}")
    
    # Run evaluation
    results = evaluator.run_comprehensive_evaluation(
        qa_dataset=datasets.get('qa'),
        instruction_dataset=datasets.get('instruction'),
        sample_size=config.get('sample_size', 1000),
        output_dir=output_dir
    )
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Amharic LLM")
    parser.add_argument('--model', type=str, required=True, help="Path to model")
    parser.add_argument('--config', type=str, help="Path to evaluation config")
    parser.add_argument('--output', type=str, default="./evaluation_results", help="Output directory")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    if args.config:
        evaluate_model_from_config(args.config, args.model, args.output)
    else:
        evaluator = AmharicLLMEvaluator(args.model)
        logger.info("Evaluator initialized. Use run_comprehensive_evaluation() method.")