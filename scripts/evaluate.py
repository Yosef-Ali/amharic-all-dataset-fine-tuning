#!/usr/bin/env python3
"""Evaluation script for Amharic LLM models"""

import os
import sys
import argparse
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from evaluator import AmharicLLMEvaluator
from data_loader import AmharicDatasetLoader
from utils import setup_logging, load_config, save_json

logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Evaluate Amharic LLM models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model arguments
    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help="Path to the model to evaluate"
    )
    
    # Configuration arguments
    parser.add_argument(
        '--config', '-c',
        type=str,
        default="configs/evaluation_config.yaml",
        help="Path to evaluation configuration file"
    )
    
    parser.add_argument(
        '--profile',
        type=str,
        choices=['quick', 'standard', 'comprehensive'],
        default='standard',
        help="Evaluation profile to use"
    )
    
    # Task selection
    parser.add_argument(
        '--tasks',
        nargs='+',
        choices=['qa', 'instruction_following', 'language_modeling', 'translation'],
        help="Specific tasks to evaluate (default: all enabled in config)"
    )
    
    # Dataset arguments
    parser.add_argument(
        '--data-dir',
        type=str,
        default="./data",
        help="Directory containing datasets"
    )
    
    parser.add_argument(
        '--sample-size',
        type=int,
        help="Override sample size from config"
    )
    
    # Output arguments
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results"
    )
    
    parser.add_argument(
        '--run-name',
        type=str,
        help="Name for this evaluation run (default: model name + timestamp)"
    )
    
    # Generation parameters
    parser.add_argument(
        '--max-new-tokens',
        type=int,
        help="Maximum new tokens to generate"
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        help="Generation temperature"
    )
    
    parser.add_argument(
        '--top-p',
        type=float,
        help="Top-p sampling parameter"
    )
    
    # Hardware settings
    parser.add_argument(
        '--batch-size',
        type=int,
        help="Batch size for evaluation"
    )
    
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        help="Disable CUDA even if available"
    )
    
    # Logging
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help="Suppress most output"
    )
    
    # Debugging
    parser.add_argument(
        '--debug',
        action='store_true',
        help="Enable debug mode"
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help="Show what would be evaluated without running"
    )
    
    return parser.parse_args()


def load_evaluation_config(config_path: str, profile: str = 'standard') -> Dict[str, Any]:
    """Load and process evaluation configuration"""
    config = load_config(config_path)
    
    # Apply profile if specified
    if profile and profile in config.get('profiles', {}):
        profile_config = config['profiles'][profile]
        
        # Merge profile settings
        for key, value in profile_config.items():
            if isinstance(value, dict) and key in config:
                config[key].update(value)
            else:
                config[key] = value
    
    return config


def setup_output_directory(output_dir: str, run_name: Optional[str] = None) -> str:
    """Setup output directory for evaluation results"""
    if run_name:
        output_path = os.path.join(output_dir, run_name)
    else:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"evaluation_{timestamp}")
    
    os.makedirs(output_path, exist_ok=True)
    return output_path


def load_datasets(config: Dict[str, Any], data_dir: str, tasks: list) -> Dict[str, Any]:
    """Load datasets for evaluation"""
    logger.info("Loading datasets...")
    
    data_loader = AmharicDatasetLoader(data_dir=data_dir)
    datasets = {}
    
    for task in tasks:
        if task not in config.get('tasks', {}):
            logger.warning(f"Task '{task}' not found in config, skipping")
            continue
        
        task_config = config['tasks'][task]
        if not task_config.get('enabled', True):
            logger.info(f"Task '{task}' is disabled, skipping")
            continue
        
        task_datasets = task_config.get('datasets', [])
        
        for dataset_name in task_datasets:
            if dataset_name in datasets:
                continue
            
            try:
                logger.info(f"Loading dataset: {dataset_name}")
                
                if dataset_name == 'amqa':
                    datasets[dataset_name] = data_loader.download_amqa()
                elif dataset_name == 'walia_llm':
                    datasets[dataset_name] = data_loader.download_walia_llm()
                elif dataset_name == 'aya_amharic':
                    datasets[dataset_name] = data_loader.download_aya_amharic()
                elif dataset_name == 'm2lingual':
                    datasets[dataset_name] = data_loader.download_m2lingual()
                elif dataset_name == 'masakhane':
                    datasets[dataset_name] = data_loader.download_masakhane_nlu()
                else:
                    logger.warning(f"Unknown dataset: {dataset_name}")
                
            except Exception as e:
                logger.error(f"Failed to load dataset {dataset_name}: {e}")
    
    return datasets


def run_evaluation(
    model_path: str,
    config: Dict[str, Any],
    datasets: Dict[str, Any],
    tasks: list,
    output_dir: str,
    args: argparse.Namespace
) -> Dict[str, Any]:
    """Run the evaluation"""
    logger.info(f"Initializing evaluator for model: {model_path}")
    
    # Initialize evaluator
    evaluator = AmharicLLMEvaluator(
        model_path=model_path,
        max_seq_length=config.get('model', {}).get('max_seq_length', 2048)
    )
    
    results = {}
    
    for task in tasks:
        if task not in config.get('tasks', {}):
            continue
        
        task_config = config['tasks'][task]
        if not task_config.get('enabled', True):
            continue
        
        logger.info(f"Running {task} evaluation...")
        
        # Get sample size
        sample_size = args.sample_size or task_config.get('sample_size')
        
        try:
            if task == 'qa':
                # Use AmQA dataset
                dataset = datasets.get('amqa')
                if dataset:
                    result = evaluator.evaluate_qa_dataset(dataset, sample_size)
                    results[task] = result
            
            elif task == 'instruction_following':
                # Use Walia-LLM or AYA dataset
                dataset = datasets.get('walia_llm') or datasets.get('aya_amharic')
                if dataset:
                    result = evaluator.evaluate_instruction_following(dataset, sample_size)
                    results[task] = result
            
            elif task == 'language_modeling':
                # Use any text dataset
                dataset = datasets.get('walia_llm') or datasets.get('m2lingual')
                if dataset:
                    result = evaluator.evaluate_language_modeling(dataset, sample_size)
                    results[task] = result
            
            elif task == 'translation':
                logger.warning(f"Translation evaluation not yet implemented")
            
        except Exception as e:
            logger.error(f"Error in {task} evaluation: {e}")
            if args.debug:
                raise
    
    # Save results
    logger.info(f"Saving results to {output_dir}")
    
    # Save detailed results
    save_json(results, os.path.join(output_dir, 'evaluation_results.json'))
    
    # Create summary
    summary = create_evaluation_summary(results, model_path, config, args)
    save_json(summary, os.path.join(output_dir, 'evaluation_summary.json'))
    
    # Save configuration used
    with open(os.path.join(output_dir, 'evaluation_config.yaml'), 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # Create markdown report if requested
    if config.get('output', {}).get('create_report', True):
        create_markdown_report(results, summary, output_dir)
    
    return results


def create_evaluation_summary(results: Dict[str, Any], model_path: str, config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Create evaluation summary"""
    from datetime import datetime
    
    summary = {
        'model_path': model_path,
        'evaluation_date': datetime.now().isoformat(),
        'config_profile': args.profile,
        'tasks_evaluated': list(results.keys()),
        'metrics': {}
    }
    
    # Extract key metrics
    for task, task_results in results.items():
        if 'metrics' in task_results:
            summary['metrics'][task] = task_results['metrics']
    
    # Calculate overall scores
    if 'qa' in results and 'instruction_following' in results:
        qa_rouge = results['qa']['metrics'].get('rougeL', 0)
        inst_rouge = results['instruction_following']['metrics'].get('rougeL', 0)
        summary['overall_rouge_l'] = (qa_rouge + inst_rouge) / 2
    
    return summary


def create_markdown_report(results: Dict[str, Any], summary: Dict[str, Any], output_dir: str):
    """Create markdown evaluation report"""
    report_path = os.path.join(output_dir, 'evaluation_report.md')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# Amharic LLM Evaluation Report\n\n")
        f.write(f"**Model:** {summary['model_path']}\n")
        f.write(f"**Date:** {summary['evaluation_date']}\n")
        f.write(f"**Profile:** {summary['config_profile']}\n\n")
        
        f.write("## Summary\n\n")
        f.write(f"Tasks evaluated: {', '.join(summary['tasks_evaluated'])}\n\n")
        
        if 'overall_rouge_l' in summary:
            f.write(f"**Overall ROUGE-L Score:** {summary['overall_rouge_l']:.4f}\n\n")
        
        f.write("## Detailed Results\n\n")
        
        for task, task_results in results.items():
            f.write(f"### {task.replace('_', ' ').title()}\n\n")
            
            if 'metrics' in task_results:
                metrics = task_results['metrics']
                
                f.write("| Metric | Score |\n")
                f.write("|--------|-------|\n")
                
                for metric, score in metrics.items():
                    if isinstance(score, (int, float)):
                        f.write(f"| {metric} | {score:.4f} |\n")
                    else:
                        f.write(f"| {metric} | {score} |\n")
                
                f.write("\n")
            
            # Add type-specific metrics if available
            if 'type_metrics' in task_results:
                f.write("#### By Instruction Type\n\n")
                f.write("| Type | Count | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU |\n")
                f.write("|------|-------|---------|---------|---------|------|\n")
                
                for inst_type, type_metrics in task_results['type_metrics'].items():
                    f.write(f"| {inst_type} | {type_metrics['count']} | "
                           f"{type_metrics['rouge1']:.3f} | {type_metrics['rouge2']:.3f} | "
                           f"{type_metrics['rougeL']:.3f} | {type_metrics['bleu']:.3f} |\n")
                
                f.write("\n")
    
    logger.info(f"Markdown report saved to {report_path}")


def main():
    """Main function"""
    args = parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.debug else (
        logging.WARNING if args.quiet else (
            logging.INFO if not args.verbose else logging.DEBUG
        )
    )
    setup_logging(level=log_level)
    
    try:
        # Load configuration
        logger.info(f"Loading configuration from {args.config}")
        config = load_evaluation_config(args.config, args.profile)
        
        # Override config with command line arguments
        if args.max_new_tokens:
            config.setdefault('generation', {})['max_new_tokens'] = args.max_new_tokens
        if args.temperature:
            config.setdefault('generation', {})['temperature'] = args.temperature
        if args.top_p:
            config.setdefault('generation', {})['top_p'] = args.top_p
        if args.batch_size:
            config.setdefault('hardware', {})['batch_size'] = args.batch_size
        if args.no_cuda:
            config.setdefault('hardware', {})['use_cuda'] = False
        
        # Determine tasks to run
        if args.tasks:
            tasks = args.tasks
        else:
            tasks = [task for task, task_config in config.get('tasks', {}).items() 
                    if task_config.get('enabled', True)]
        
        logger.info(f"Tasks to evaluate: {tasks}")
        
        if args.dry_run:
            logger.info("Dry run mode - showing what would be evaluated:")
            logger.info(f"Model: {args.model}")
            logger.info(f"Tasks: {tasks}")
            logger.info(f"Profile: {args.profile}")
            logger.info(f"Output directory: {args.output_dir}")
            return
        
        # Setup output directory
        output_dir = setup_output_directory(args.output_dir, args.run_name)
        logger.info(f"Results will be saved to: {output_dir}")
        
        # Load datasets
        datasets = load_datasets(config, args.data_dir, tasks)
        
        if not datasets:
            logger.error("No datasets loaded. Cannot proceed with evaluation.")
            return 1
        
        logger.info(f"Loaded datasets: {list(datasets.keys())}")
        
        # Run evaluation
        results = run_evaluation(
            args.model, config, datasets, tasks, output_dir, args
        )
        
        logger.info("Evaluation completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        
        # Print summary
        print("\n" + "="*50)
        print("EVALUATION SUMMARY")
        print("="*50)
        
        for task, task_results in results.items():
            if 'metrics' in task_results:
                print(f"\n{task.upper()}:")
                metrics = task_results['metrics']
                
                if 'rouge1' in metrics:
                    print(f"  ROUGE-1: {metrics['rouge1']:.4f}")
                if 'rouge2' in metrics:
                    print(f"  ROUGE-2: {metrics['rouge2']:.4f}")
                if 'rougeL' in metrics:
                    print(f"  ROUGE-L: {metrics['rougeL']:.4f}")
                if 'bleu' in metrics:
                    print(f"  BLEU: {metrics['bleu']:.4f}")
                if 'perplexity' in metrics:
                    print(f"  Perplexity: {metrics['perplexity']:.2f}")
                if 'exact_match' in metrics:
                    print(f"  Exact Match: {metrics['exact_match']:.4f}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        if args.debug:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())