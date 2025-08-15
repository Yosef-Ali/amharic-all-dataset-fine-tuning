#!/usr/bin/env python3
"""
Inference script for Amharic LLM
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from unsloth import FastLanguageModel


def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


class AmharicLLMInference:
    """Inference class for Amharic LLM"""
    
    def __init__(self, model_path: str, max_seq_length: int = 2048, load_in_4bit: bool = True):
        """
        Initialize the inference model
        
        Args:
            model_path: Path to the fine-tuned model
            max_seq_length: Maximum sequence length
            load_in_4bit: Whether to load in 4-bit precision
        """
        self.model_path = model_path
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.tokenizer = None
        self.logger = logging.getLogger(__name__)
        
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer"""
        self.logger.info(f"Loading model from {self.model_path}")
        
        try:
            # Try loading with Unsloth first (for fine-tuned models)
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=self.max_seq_length,
                dtype=None,
                load_in_4bit=self.load_in_4bit,
            )
            self.logger.info("Model loaded with Unsloth optimization")
        except Exception as e:
            self.logger.warning(f"Failed to load with Unsloth: {e}")
            self.logger.info("Falling back to standard transformers loading...")
            
            # Fallback to standard transformers
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                load_in_4bit=self.load_in_4bit if torch.cuda.is_available() else False
            )
        
        # Enable inference mode
        FastLanguageModel.for_inference(self.model)
        
        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.logger.info("Model loaded successfully")
    
    def format_prompt(self, instruction: str, input_text: str = "", system_message: str = "") -> str:
        """Format prompt using Alpaca template"""
        if system_message:
            prompt = f"### System:\n{system_message}\n\n"
        else:
            prompt = ""
        
        prompt += f"### Instruction:\n{instruction}\n\n"
        
        if input_text.strip():
            prompt += f"### Input:\n{input_text}\n\n"
        
        prompt += "### Response:\n"
        return prompt
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        stream: bool = False
    ) -> str:
        """
        Generate response from prompt
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Repetition penalty
            do_sample: Whether to use sampling
            stream: Whether to stream output
        
        Returns:
            Generated text
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length - max_new_tokens
        )
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generation parameters
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        if stream:
            # Streaming generation
            streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation_kwargs["streamer"] = streamer
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generation_kwargs
            )
        
        if not stream:
            # Decode output
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            return generated_text.strip()
        
        return ""  # For streaming, output is printed directly
    
    def chat(
        self,
        instruction: str,
        input_text: str = "",
        system_message: str = "You are a helpful AI assistant that can communicate in Amharic.",
        **generation_kwargs
    ) -> str:
        """Chat interface with formatted prompt"""
        prompt = self.format_prompt(instruction, input_text, system_message)
        return self.generate(prompt, **generation_kwargs)


def interactive_mode(inference_model: AmharicLLMInference):
    """Interactive chat mode"""
    print("\n🤖 Amharic LLM Interactive Mode")
    print("Type 'quit' or 'exit' to stop, 'clear' to clear history\n")
    
    system_message = "You are a helpful AI assistant that can communicate in Amharic."
    
    while True:
        try:
            # Get user input
            instruction = input("👤 You: ").strip()
            
            if instruction.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if instruction.lower() == 'clear':
                os.system('clear' if os.name == 'posix' else 'cls')
                continue
            
            if not instruction:
                continue
            
            # Generate response
            print("🤖 Assistant: ", end="", flush=True)
            response = inference_model.chat(
                instruction=instruction,
                system_message=system_message,
                stream=True,
                max_new_tokens=512,
                temperature=0.7
            )
            print()  # New line after streaming
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\nError: {e}")


def batch_inference(inference_model: AmharicLLMInference, input_file: str, output_file: str):
    """Batch inference from file"""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading prompts from {input_file}")
    
    # Load input data
    with open(input_file, 'r', encoding='utf-8') as f:
        if input_file.endswith('.json'):
            data = json.load(f)
        else:
            data = [{'instruction': line.strip()} for line in f if line.strip()]
    
    results = []
    
    logger.info(f"Processing {len(data)} prompts...")
    
    for i, item in enumerate(data):
        logger.info(f"Processing prompt {i+1}/{len(data)}")
        
        instruction = item.get('instruction', '')
        input_text = item.get('input', '')
        
        if not instruction:
            continue
        
        try:
            response = inference_model.chat(
                instruction=instruction,
                input_text=input_text,
                max_new_tokens=512,
                temperature=0.7
            )
            
            results.append({
                'instruction': instruction,
                'input': input_text,
                'output': response
            })
            
        except Exception as e:
            logger.error(f"Error processing prompt {i+1}: {e}")
            results.append({
                'instruction': instruction,
                'input': input_text,
                'output': f"Error: {e}"
            })
    
    # Save results
    logger.info(f"Saving results to {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Batch inference completed. Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Run inference with fine-tuned Amharic LLM"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the fine-tuned model"
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="Load model in 4-bit precision"
    )
    
    # Generation parameters
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p sampling parameter"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling parameter"
    )
    
    # Modes
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive chat mode"
    )
    parser.add_argument(
        "--batch",
        type=str,
        help="Input file for batch inference (JSON or text)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file for batch inference results"
    )
    
    # Single prompt
    parser.add_argument(
        "--prompt",
        type=str,
        help="Single prompt for inference"
    )
    parser.add_argument(
        "--instruction",
        type=str,
        help="Instruction for single inference"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Input text for single inference"
    )
    
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize inference model
        logger.info("Initializing inference model...")
        inference_model = AmharicLLMInference(
            model_path=args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=args.load_in_4bit
        )
        
        # Run inference based on mode
        if args.interactive:
            interactive_mode(inference_model)
        elif args.batch:
            if not args.output:
                args.output = args.batch.replace('.json', '_results.json').replace('.txt', '_results.json')
            batch_inference(inference_model, args.batch, args.output)
        elif args.prompt or args.instruction:
            # Single inference
            if args.prompt:
                response = inference_model.generate(
                    args.prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k
                )
            else:
                response = inference_model.chat(
                    instruction=args.instruction,
                    input_text=args.input,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k
                )
            
            print("\n🤖 Response:")
            print(response)
        else:
            print("Please specify --interactive, --batch, --prompt, or --instruction")
            parser.print_help()
    
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        if args.verbose:
            logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()