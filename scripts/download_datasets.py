#!/usr/bin/env python3
"""
Script to download and prepare Amharic datasets
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data_loader import AmharicDatasetLoader


def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('download.log')
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare Amharic datasets for fine-tuning"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory to save datasets (default: ./data)"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["walia", "aya", "m2lingual", "amqa", "masakhane", "all"],
        default=["all"],
        help="Datasets to download (default: all)"
    )
    parser.add_argument(
        "--create-unified",
        action="store_true",
        help="Create unified dataset after downloading"
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.9,
        help="Training split ratio (default: 0.9)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Force redownload even if files exist"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting dataset download process...")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Datasets to download: {args.datasets}")
    
    try:
        # Initialize loader
        loader = AmharicDatasetLoader(data_dir=args.data_dir)
        
        # Download datasets
        if "all" in args.datasets:
            logger.info("Downloading all datasets...")
            datasets = loader.download_all()
        else:
            datasets = {}
            for dataset_name in args.datasets:
                logger.info(f"Downloading {dataset_name} dataset...")
                if dataset_name == "walia":
                    datasets["walia_llm"] = loader.download_walia_llm()
                elif dataset_name == "aya":
                    datasets["aya_amharic"] = loader.download_aya_amharic()
                elif dataset_name == "m2lingual":
                    datasets["m2lingual"] = loader.download_m2lingual()
                elif dataset_name == "amqa":
                    datasets["amqa"] = loader.download_amqa()
                elif dataset_name == "masakhane":
                    datasets["masakhane_nlu"] = loader.download_masakhane_nlu()
        
        # Store datasets in loader
        loader.datasets = datasets
        
        # Create unified dataset if requested
        if args.create_unified:
            logger.info("Creating unified dataset...")
            unified_dataset = loader.create_unified_dataset(
                train_split=args.train_split,
                seed=args.seed
            )
            logger.info(f"Unified dataset created with {len(unified_dataset['train'])} training samples")
            if 'validation' in unified_dataset:
                logger.info(f"and {len(unified_dataset['validation'])} validation samples")
        
        # Print statistics
        stats = loader.get_statistics()
        logger.info("Dataset statistics:")
        for dataset_name, count in stats.items():
            logger.info(f"  {dataset_name}: {count:,} samples")
        
        logger.info("Dataset download completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during dataset download: {str(e)}")
        if args.verbose:
            logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()