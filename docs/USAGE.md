# Usage Guide

This guide covers how to use the Amharic LLM Fine-tuning project for training, evaluation, and inference.

## Quick Start

### 1. Setup Environment

```bash
# Activate virtual environment
source amharic_llm_env/bin/activate

# Or run automated setup
python scripts/setup.py
```

### 2. Download Datasets

```bash
# Download all datasets
python scripts/download_datasets.py

# Download specific datasets
python scripts/download_datasets.py --datasets walia_llm aya_amharic

# Create unified dataset
python scripts/download_datasets.py --unified --split-ratio 0.9
```

### 3. Train Model

```bash
# Basic training with default configs
python scripts/train.py

# Training with custom configs
python scripts/train.py \
    --training-config configs/training_config.yaml \
    --model-config configs/model_config.yaml \
    --dataset-config configs/dataset_config.yaml

# Quick test training
python scripts/train.py --profile test
```

### 4. Run Inference

```bash
# Interactive chat
python scripts/inference.py --model-path outputs/final_model --mode interactive

# Single prompt
python scripts/inference.py --model-path outputs/final_model --prompt "Translate 'Hello' to Amharic"

# Batch inference
python scripts/inference.py --model-path outputs/final_model --mode batch --input-file prompts.txt
```

## Detailed Usage

### Dataset Management

#### Available Datasets

- **walia_llm**: Walia-LLM Amharic instruction dataset
- **aya_amharic**: Cohere AYA Amharic subset
- **m2lingual**: M2Lingual Amharic data
- **amqa**: AmQA question-answering dataset
- **masakhane_nlu**: Masakhane NLU tasks

#### Download Options

```bash
# Download with custom data directory
python scripts/download_datasets.py --data-dir /path/to/data

# Download with verbose logging
python scripts/download_datasets.py --verbose

# Force redownload
python scripts/download_datasets.py --force

# Set random seed for reproducibility
python scripts/download_datasets.py --seed 42
```

#### Dataset Configuration

Edit `configs/dataset_config.yaml`:

```yaml
datasets:
  walia_llm:
    source: "Walia-LLM/amharic-instruct"
    subset: null
    split: "train"
    format: "instruction"
    weight: 0.4  # 40% of unified dataset
    
  aya_amharic:
    source: "CohereForAI/aya_dataset"
    subset: "amharic"
    split: "train"
    format: "aya"
    weight: 0.3
```

### Model Training

#### Training Profiles

Predefined profiles in `configs/training_config.yaml`:

```bash
# Test profile (quick training for testing)
python scripts/train.py --profile test

# Development profile (moderate training)
python scripts/train.py --profile dev

# Production profile (full training)
python scripts/train.py --profile prod

# Quality profile (high-quality training)
python scripts/train.py --profile quality
```

#### Custom Training Parameters

```bash
python scripts/train.py \
    --epochs 3 \
    --batch-size 4 \
    --learning-rate 2e-4 \
    --max-seq-length 1024 \
    --output-dir outputs/my_model
```

#### Model Configuration

Edit `configs/model_config.yaml`:

```yaml
# Choose base model
model_name: "unsloth/llama-3.2-3b-instruct-bnb-4bit"

# LoRA parameters
lora_r: 16
lora_alpha: 16
lora_dropout: 0.1
target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]

# Quantization
load_in_4bit: true
bnb_4bit_quant_type: "nf4"
```

#### Training Monitoring

```bash
# With Weights & Biases
python scripts/train.py --wandb-project "amharic-llm" --wandb-run-name "experiment-1"

# With TensorBoard
python scripts/train.py --logging-dir logs/
# Then: tensorboard --logdir logs/
```

#### Memory Optimization

```bash
# For limited GPU memory
python scripts/train.py \
    --batch-size 1 \
    --gradient-accumulation-steps 16 \
    --gradient-checkpointing \
    --fp16
```

### Model Evaluation

#### Basic Evaluation

```bash
# Evaluate with default config
python scripts/evaluate.py --model-path outputs/final_model

# Quick evaluation
python scripts/evaluate.py --model-path outputs/final_model --profile quick

# Comprehensive evaluation
python scripts/evaluate.py --model-path outputs/final_model --profile comprehensive
```

#### Custom Evaluation

```bash
python scripts/evaluate.py \
    --model-path outputs/final_model \
    --config configs/evaluation_config.yaml \
    --tasks qa instruction_following \
    --output-dir evaluation_results/
```

#### Evaluation Tasks

- **qa**: Question answering evaluation
- **instruction_following**: Instruction following capability
- **language_modeling**: Perplexity and language modeling metrics
- **translation**: Translation quality (if applicable)

### Inference and Generation

#### Interactive Mode

```bash
python scripts/inference.py --model-path outputs/final_model --mode interactive
```

Example session:
```
> Translate "Good morning" to Amharic
እንደምን አደሩ

> What is the capital of Ethiopia?
የኢትዮጵያ ዋና ከተማ አዲስ አበባ ነው።

> exit
```

#### Batch Processing

```bash
# Create input file
echo "Translate 'Hello' to Amharic" > prompts.txt
echo "What is AI?" >> prompts.txt

# Run batch inference
python scripts/inference.py \
    --model-path outputs/final_model \
    --mode batch \
    --input-file prompts.txt \
    --output-file responses.txt
```

#### Generation Parameters

```bash
python scripts/inference.py \
    --model-path outputs/final_model \
    --max-new-tokens 256 \
    --temperature 0.7 \
    --top-p 0.9 \
    --top-k 50 \
    --repetition-penalty 1.1
```

### Advanced Usage

#### Custom Preprocessing

```python
from src.preprocessor import AmharicPreprocessor

preprocessor = AmharicPreprocessor()

# Custom text cleaning
clean_text = preprocessor.clean_text("ሰላም! እንዴት ነህ?")

# Language detection
is_amharic = preprocessor.is_amharic("ሰላም")

# Custom formatting
formatted = preprocessor.format_with_template(
    instruction="Translate to English",
    input_text="ሰላም",
    output_text="Hello",
    template="alpaca"
)
```

#### Custom Training Loop

```python
from src.trainer import UnslothTrainer
from src.data_loader import AmharicDatasetLoader

# Load data
loader = AmharicDatasetLoader("data/")
dataset = loader.create_unified_dataset()

# Setup trainer
model_config = {...}
training_config = {...}
trainer = UnslothTrainer(model_config, training_config)

# Train
trainer.setup_model()
trainer.train(dataset)
trainer.save_model("outputs/custom_model")
```

#### Model Export

```bash
# Export to GGUF format
python scripts/train.py --export-gguf --gguf-path outputs/model.gguf

# Push to Hugging Face Hub
python scripts/train.py \
    --push-to-hub \
    --hub-model-id "your-username/amharic-llm" \
    --hub-token "your_token"
```

### Configuration Management

#### Configuration Files

- `configs/training_config.yaml`: Training hyperparameters
- `configs/model_config.yaml`: Model architecture and LoRA settings
- `configs/dataset_config.yaml`: Dataset sources and processing
- `configs/evaluation_config.yaml`: Evaluation tasks and metrics

#### Configuration Overrides

```bash
# Override specific parameters
python scripts/train.py \
    --training-config configs/training_config.yaml \
    --epochs 5 \
    --learning-rate 1e-4

# Use different model
python scripts/train.py \
    --model-config configs/model_config.yaml \
    --model-name "unsloth/llama-3.2-1b-instruct-bnb-4bit"
```

#### Profile System

Profiles allow quick configuration switching:

```yaml
# In training_config.yaml
profiles:
  test:
    num_train_epochs: 1
    max_steps: 10
    per_device_train_batch_size: 1
    
  prod:
    num_train_epochs: 3
    per_device_train_batch_size: 4
    gradient_accumulation_steps: 4
```

### Monitoring and Logging

#### Weights & Biases Integration

```bash
# Setup W&B
wandb login

# Train with W&B logging
python scripts/train.py \
    --wandb-project "amharic-llm" \
    --wandb-run-name "experiment-1" \
    --wandb-tags "baseline,llama-3.2"
```

#### Local Logging

```bash
# Enable verbose logging
python scripts/train.py --verbose

# Custom log directory
python scripts/train.py --logging-dir logs/experiment-1/
```

#### Progress Tracking

```python
from src.utils import ProgressTracker

tracker = ProgressTracker()
tracker.start_training(total_steps=1000)

for step in range(1000):
    # Training step
    loss = train_step()
    tracker.update(step, {"loss": loss})
    
    if step % 100 == 0:
        print(tracker.get_summary())
```

### Testing and Validation

#### Running Tests

```bash
# Run all tests
python tests/run_tests.py

# Run specific test module
python tests/run_tests.py -m test_data_loader

# Run with coverage
coverage run -m unittest discover tests/
coverage report
```

#### Validation During Training

```yaml
# In training_config.yaml
evaluation_strategy: "steps"
eval_steps: 500
load_best_model_at_end: true
metric_for_best_model: "eval_loss"
```

### Troubleshooting

#### Common Issues

1. **Out of Memory**
   ```bash
   # Reduce batch size
   python scripts/train.py --batch-size 1 --gradient-accumulation-steps 8
   ```

2. **Slow Training**
   ```bash
   # Enable optimizations
   python scripts/train.py --fp16 --gradient-checkpointing
   ```

3. **Dataset Loading Issues**
   ```bash
   # Clear cache and redownload
   rm -rf ~/.cache/huggingface/
   python scripts/download_datasets.py --force
   ```

4. **Model Loading Errors**
   ```bash
   # Check model path
   ls -la outputs/final_model/
   
   # Verify model files
   python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('outputs/final_model')"
   ```

#### Debug Mode

```bash
# Enable debug logging
python scripts/train.py --verbose --logging-level DEBUG

# Use smaller dataset for testing
python scripts/train.py --max-train-samples 100 --max-eval-samples 50
```

### Best Practices

#### Training

1. **Start Small**: Use test profile first
2. **Monitor Metrics**: Watch loss and evaluation metrics
3. **Save Checkpoints**: Enable regular checkpointing
4. **Use Validation**: Set aside validation data
5. **Experiment Tracking**: Use W&B or similar tools

#### Data Preparation

1. **Quality Over Quantity**: Clean data is more important than large datasets
2. **Balanced Datasets**: Use dataset balancing features
3. **Proper Formatting**: Ensure consistent instruction formatting
4. **Language Filtering**: Filter non-Amharic content

#### Model Selection

1. **Start with Smaller Models**: Use 1B or 3B parameter models first
2. **Appropriate Quantization**: Use 4-bit for memory efficiency
3. **LoRA Configuration**: Start with r=16, alpha=16
4. **Context Length**: Match your use case requirements

### Examples

#### Complete Training Pipeline

```bash
#!/bin/bash
# complete_training.sh

# 1. Setup environment
source amharic_llm_env/bin/activate

# 2. Download datasets
python scripts/download_datasets.py --unified --verbose

# 3. Train model
python scripts/train.py \
    --profile prod \
    --wandb-project "amharic-llm" \
    --wandb-run-name "production-run-1" \
    --output-dir outputs/prod_model

# 4. Evaluate model
python scripts/evaluate.py \
    --model-path outputs/prod_model \
    --profile comprehensive \
    --output-dir evaluation_results/

# 5. Export model
python scripts/train.py \
    --model-path outputs/prod_model \
    --export-gguf \
    --gguf-path outputs/prod_model.gguf

echo "Training pipeline completed!"
```

#### Custom Dataset Integration

```python
# custom_dataset.py
from datasets import Dataset
from src.preprocessor import AmharicPreprocessor

# Load your custom data
data = {
    'instruction': ['Translate to Amharic', 'Explain this concept'],
    'input': ['Hello world', 'Machine learning'],
    'output': ['ሰላም ዓለም', 'የማሽን ትምህርት']
}

dataset = Dataset.from_dict(data)

# Preprocess
preprocessor = AmharicPreprocessor()
processed_dataset = preprocessor.preprocess_dataset(
    dataset, 
    template='alpaca',
    text_column='formatted_text'
)

# Use in training
from src.trainer import UnslothTrainer
trainer = UnslothTrainer(model_config, training_config)
trainer.setup_model()
trainer.train(processed_dataset)
```

For more advanced usage and API documentation, see the individual module documentation in the `src/` directory.