# API Documentation

This document provides detailed API documentation for all modules in the Amharic LLM Fine-tuning project.

## Table of Contents

- [Data Loading (`src.data_loader`)](#data-loading)
- [Preprocessing (`src.preprocessor`)](#preprocessing)
- [Training (`src.trainer`)](#training)
- [Evaluation (`src.evaluator`)](#evaluation)
- [Utilities (`src.utils`)](#utilities)

## Data Loading

### `AmharicDatasetLoader`

Handles downloading and processing of Amharic datasets.

```python
from src.data_loader import AmharicDatasetLoader

loader = AmharicDatasetLoader(data_dir="data/")
```

#### Constructor

```python
AmharicDatasetLoader(data_dir: str = "data/")
```

**Parameters:**
- `data_dir` (str): Directory to store downloaded datasets

#### Methods

##### `download_walia_llm()`

```python
download_walia_llm(force_download: bool = False) -> Dataset
```

Downloads the Walia-LLM Amharic instruction dataset.

**Parameters:**
- `force_download` (bool): Force redownload if dataset exists

**Returns:**
- `Dataset`: Loaded Walia-LLM dataset

**Example:**
```python
dataset = loader.download_walia_llm()
print(f"Dataset size: {len(dataset)}")
```

##### `download_aya_amharic()`

```python
download_aya_amharic(force_download: bool = False) -> Dataset
```

Downloads the Cohere AYA Amharic subset.

**Parameters:**
- `force_download` (bool): Force redownload if dataset exists

**Returns:**
- `Dataset`: Loaded AYA Amharic dataset

##### `download_m2lingual()`

```python
download_m2lingual(force_download: bool = False) -> Dataset
```

Downloads the M2Lingual Amharic dataset.

**Parameters:**
- `force_download` (bool): Force redownload if dataset exists

**Returns:**
- `Dataset`: Loaded M2Lingual dataset

##### `download_amqa()`

```python
download_amqa(force_download: bool = False) -> Dataset
```

Downloads the AmQA question-answering dataset.

**Parameters:**
- `force_download` (bool): Force redownload if dataset exists

**Returns:**
- `Dataset`: Loaded AmQA dataset

##### `download_masakhane_nlu()`

```python
download_masakhane_nlu(force_download: bool = False) -> Dataset
```

Downloads Masakhane NLU tasks for Amharic.

**Parameters:**
- `force_download` (bool): Force redownload if dataset exists

**Returns:**
- `Dataset`: Loaded Masakhane NLU dataset

##### `create_unified_dataset()`

```python
create_unified_dataset(
    datasets: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
    train_split: float = 0.9,
    seed: int = 42
) -> DatasetDict
```

Creates a unified dataset from multiple sources.

**Parameters:**
- `datasets` (List[str], optional): List of dataset names to include
- `weights` (Dict[str, float], optional): Sampling weights for each dataset
- `train_split` (float): Proportion of data for training
- `seed` (int): Random seed for reproducibility

**Returns:**
- `DatasetDict`: Dictionary with 'train' and 'validation' splits

**Example:**
```python
unified = loader.create_unified_dataset(
    datasets=['walia_llm', 'aya_amharic'],
    weights={'walia_llm': 0.7, 'aya_amharic': 0.3},
    train_split=0.9
)
print(f"Train size: {len(unified['train'])}")
print(f"Val size: {len(unified['validation'])}")
```

##### `is_amharic_text()`

```python
is_amharic_text(text: str, threshold: float = 0.5) -> bool
```

Detects if text contains Amharic characters.

**Parameters:**
- `text` (str): Text to analyze
- `threshold` (float): Minimum proportion of Amharic characters

**Returns:**
- `bool`: True if text is predominantly Amharic

## Preprocessing

### `AmharicPreprocessor`

Handles text preprocessing and dataset formatting.

```python
from src.preprocessor import AmharicPreprocessor

preprocessor = AmharicPreprocessor()
```

#### Methods

##### `normalize_amharic()`

```python
normalize_amharic(text: str) -> str
```

Normalizes Amharic text by standardizing characters and formatting.

**Parameters:**
- `text` (str): Input Amharic text

**Returns:**
- `str`: Normalized text

**Example:**
```python
normalized = preprocessor.normalize_amharic("ሰላም  ዓለም!")
print(normalized)  # "ሰላም ዓለም!"
```

##### `clean_text()`

```python
clean_text(text: str) -> str
```

Cleans text by removing unwanted characters and formatting.

**Parameters:**
- `text` (str): Input text

**Returns:**
- `str`: Cleaned text

##### `is_amharic()`

```python
is_amharic(text: str, threshold: float = 0.3) -> bool
```

Detects if text is in Amharic.

**Parameters:**
- `text` (str): Text to analyze
- `threshold` (float): Minimum proportion of Amharic characters

**Returns:**
- `bool`: True if text is Amharic

##### `detect_language()`

```python
detect_language(text: str) -> str
```

Detects the language of input text.

**Parameters:**
- `text` (str): Input text

**Returns:**
- `str`: Detected language code

##### `format_with_template()`

```python
format_with_template(
    instruction: str,
    input_text: str = "",
    output_text: str = "",
    template: str = "alpaca"
) -> str
```

Formats text using instruction templates.

**Parameters:**
- `instruction` (str): Instruction text
- `input_text` (str): Input context
- `output_text` (str): Expected output
- `template` (str): Template type ('alpaca' or 'chatml')

**Returns:**
- `str`: Formatted text

**Example:**
```python
formatted = preprocessor.format_with_template(
    instruction="Translate to English",
    input_text="ሰላም",
    output_text="Hello",
    template="alpaca"
)
```

##### `preprocess_dataset()`

```python
preprocess_dataset(
    dataset: Dataset,
    template: str = "alpaca",
    text_column: str = "text",
    instruction_column: str = "instruction",
    input_column: str = "input",
    output_column: str = "output"
) -> Dataset
```

Preprocesses a dataset for training.

**Parameters:**
- `dataset` (Dataset): Input dataset
- `template` (str): Instruction template
- `text_column` (str): Name of output text column
- `instruction_column` (str): Name of instruction column
- `input_column` (str): Name of input column
- `output_column` (str): Name of output column

**Returns:**
- `Dataset`: Preprocessed dataset

##### `filter_by_length()`

```python
filter_by_length(
    dataset: Dataset,
    min_length: int = 10,
    max_length: int = 2048,
    text_column: str = "text"
) -> Dataset
```

Filters dataset by text length.

**Parameters:**
- `dataset` (Dataset): Input dataset
- `min_length` (int): Minimum text length
- `max_length` (int): Maximum text length
- `text_column` (str): Column to filter by

**Returns:**
- `Dataset`: Filtered dataset

##### `filter_by_language()`

```python
filter_by_language(
    dataset: Dataset,
    target_language: str = "amharic",
    text_column: str = "text",
    threshold: float = 0.3
) -> Dataset
```

Filters dataset by language.

**Parameters:**
- `dataset` (Dataset): Input dataset
- `target_language` (str): Target language
- `text_column` (str): Column to analyze
- `threshold` (float): Language detection threshold

**Returns:**
- `Dataset`: Filtered dataset

##### `balance_dataset()`

```python
balance_dataset(
    dataset: Dataset,
    max_samples_per_category: int = 1000,
    category_column: str = "category",
    seed: int = 42
) -> Dataset
```

Balances dataset across categories.

**Parameters:**
- `dataset` (Dataset): Input dataset
- `max_samples_per_category` (int): Maximum samples per category
- `category_column` (str): Column defining categories
- `seed` (int): Random seed

**Returns:**
- `Dataset`: Balanced dataset

## Training

### `UnslothTrainer`

Handles model training with Unsloth optimizations.

```python
from src.trainer import UnslothTrainer

trainer = UnslothTrainer(model_config, training_config)
```

#### Constructor

```python
UnslothTrainer(
    model_config: Dict[str, Any],
    training_config: Dict[str, Any]
)
```

**Parameters:**
- `model_config` (Dict): Model configuration
- `training_config` (Dict): Training configuration

#### Methods

##### `setup_model()`

```python
setup_model() -> None
```

Initializes the model and tokenizer.

**Example:**
```python
trainer.setup_model()
print(f"Model loaded: {trainer.model.config.name_or_path}")
```

##### `create_training_arguments()`

```python
create_training_arguments() -> TrainingArguments
```

Creates training arguments from configuration.

**Returns:**
- `TrainingArguments`: Configured training arguments

##### `train()`

```python
train(dataset: Dataset) -> SFTTrainer
```

Trains the model on the provided dataset.

**Parameters:**
- `dataset` (Dataset): Training dataset

**Returns:**
- `SFTTrainer`: Trained model trainer

**Example:**
```python
trainer.setup_model()
result = trainer.train(dataset)
print(f"Training completed. Final loss: {result.state.log_history[-1]['train_loss']}")
```

##### `save_model()`

```python
save_model(save_path: str) -> None
```

Saves the trained model.

**Parameters:**
- `save_path` (str): Path to save the model

##### `save_model_gguf()`

```python
save_model_gguf(
    save_path: str,
    quantization_method: str = "q4_k_m"
) -> None
```

Saves model in GGUF format.

**Parameters:**
- `save_path` (str): Path to save GGUF file
- `quantization_method` (str): Quantization method

##### `get_model_info()`

```python
get_model_info() -> Dict[str, Any]
```

Returns information about the model.

**Returns:**
- `Dict`: Model information

##### `estimate_training_time()`

```python
estimate_training_time(dataset: Dataset) -> Dict[str, float]
```

Estimates training time for the dataset.

**Parameters:**
- `dataset` (Dataset): Training dataset

**Returns:**
- `Dict`: Time estimates

## Evaluation

### `AmharicLLMEvaluator`

Handles model evaluation and metrics computation.

```python
from src.evaluator import AmharicLLMEvaluator

evaluator = AmharicLLMEvaluator(model_path="outputs/model")
```

#### Constructor

```python
AmharicLLMEvaluator(
    model_path: str,
    device: str = "auto",
    use_unsloth: bool = True
)
```

**Parameters:**
- `model_path` (str): Path to the model
- `device` (str): Device to use for inference
- `use_unsloth` (bool): Whether to use Unsloth optimizations

#### Methods

##### `generate_response()`

```python
generate_response(
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.1
) -> str
```

Generates a response for a given prompt.

**Parameters:**
- `prompt` (str): Input prompt
- `max_new_tokens` (int): Maximum tokens to generate
- `temperature` (float): Sampling temperature
- `top_p` (float): Top-p sampling parameter
- `top_k` (int): Top-k sampling parameter
- `repetition_penalty` (float): Repetition penalty

**Returns:**
- `str`: Generated response

##### `calculate_perplexity()`

```python
calculate_perplexity(texts: List[str]) -> float
```

Calculates perplexity for a list of texts.

**Parameters:**
- `texts` (List[str]): List of texts

**Returns:**
- `float`: Average perplexity

##### `evaluate_qa_dataset()`

```python
evaluate_qa_dataset(
    dataset: Dataset,
    question_column: str = "question",
    answer_column: str = "answer",
    context_column: str = None
) -> Dict[str, float]
```

Evaluates model on QA dataset.

**Parameters:**
- `dataset` (Dataset): QA dataset
- `question_column` (str): Question column name
- `answer_column` (str): Answer column name
- `context_column` (str, optional): Context column name

**Returns:**
- `Dict`: Evaluation metrics

##### `evaluate_instruction_following()`

```python
evaluate_instruction_following(
    dataset: Dataset,
    instruction_column: str = "instruction",
    input_column: str = "input",
    output_column: str = "output"
) -> Dict[str, float]
```

Evaluates instruction following capability.

**Parameters:**
- `dataset` (Dataset): Instruction dataset
- `instruction_column` (str): Instruction column name
- `input_column` (str): Input column name
- `output_column` (str): Output column name

**Returns:**
- `Dict`: Evaluation metrics

##### `run_comprehensive_evaluation()`

```python
run_comprehensive_evaluation(
    datasets: Dict[str, Dataset],
    tasks: List[str] = None
) -> Dict[str, Dict[str, float]]
```

Runs comprehensive evaluation across multiple tasks.

**Parameters:**
- `datasets` (Dict[str, Dataset]): Dictionary of datasets by task
- `tasks` (List[str], optional): List of tasks to evaluate

**Returns:**
- `Dict`: Nested dictionary of results by task and metric

## Utilities

### Utility Functions

#### `set_seed()`

```python
from src.utils import set_seed

set_seed(seed: int = 42) -> None
```

Sets random seed for reproducibility.

**Parameters:**
- `seed` (int): Random seed value

#### `load_config()`

```python
from src.utils import load_config

load_config(config_path: str) -> Dict[str, Any]
```

Loads YAML configuration file.

**Parameters:**
- `config_path` (str): Path to config file

**Returns:**
- `Dict`: Configuration dictionary

#### `save_config()`

```python
from src.utils import save_config

save_config(config: Dict[str, Any], config_path: str) -> None
```

Saves configuration to YAML file.

**Parameters:**
- `config` (Dict): Configuration dictionary
- `config_path` (str): Path to save config

#### `setup_logging()`

```python
from src.utils import setup_logging

setup_logging(
    level: str = "INFO",
    log_file: str = None,
    format_string: str = None
) -> logging.Logger
```

Sets up logging configuration.

**Parameters:**
- `level` (str): Logging level
- `log_file` (str, optional): Log file path
- `format_string` (str, optional): Custom format string

**Returns:**
- `Logger`: Configured logger

#### `get_device()`

```python
from src.utils import get_device

get_device() -> torch.device
```

Returns the best available PyTorch device.

**Returns:**
- `torch.device`: Best available device

#### `get_model_size()`

```python
from src.utils import get_model_size

get_model_size(model_path: str) -> Dict[str, Any]
```

Gets information about model size.

**Parameters:**
- `model_path` (str): Path to model

**Returns:**
- `Dict`: Model size information

#### `format_number()`

```python
from src.utils import format_number

format_number(num: float, precision: int = 2) -> str
```

Formats numbers with appropriate units.

**Parameters:**
- `num` (float): Number to format
- `precision` (int): Decimal precision

**Returns:**
- `str`: Formatted number string

### `ProgressTracker`

Tracks training progress and metrics.

```python
from src.utils import ProgressTracker

tracker = ProgressTracker()
```

#### Methods

##### `start_training()`

```python
start_training(total_steps: int) -> None
```

Initializes training tracking.

**Parameters:**
- `total_steps` (int): Total training steps

##### `update()`

```python
update(step: int, metrics: Dict[str, float]) -> None
```

Updates progress with new metrics.

**Parameters:**
- `step` (int): Current step
- `metrics` (Dict[str, float]): Step metrics

##### `get_summary()`

```python
get_summary() -> Dict[str, Any]
```

Returns training summary.

**Returns:**
- `Dict`: Training summary

##### `save_progress()`

```python
save_progress(filepath: str) -> None
```

Saves progress to file.

**Parameters:**
- `filepath` (str): Path to save progress

## Error Handling

All modules include comprehensive error handling:

```python
try:
    loader = AmharicDatasetLoader("data/")
    dataset = loader.download_walia_llm()
except Exception as e:
    print(f"Error loading dataset: {e}")
    # Handle error appropriately
```

## Type Hints

All functions include proper type hints for better IDE support and code clarity:

```python
from typing import List, Dict, Optional, Union, Any
from datasets import Dataset, DatasetDict
from transformers import PreTrainedModel, PreTrainedTokenizer
```

## Configuration Schemas

For configuration validation, refer to the example configs in the `configs/` directory:

- `model_config.yaml`: Model and LoRA configuration
- `training_config.yaml`: Training hyperparameters
- `dataset_config.yaml`: Dataset sources and processing
- `evaluation_config.yaml`: Evaluation tasks and metrics

Each configuration file includes detailed comments explaining all available options.