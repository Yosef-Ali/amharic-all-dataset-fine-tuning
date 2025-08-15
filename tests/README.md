# Tests

This directory contains comprehensive tests for the Amharic LLM Fine-tuning project.

## Test Structure

```
tests/
├── README.md              # This file
├── run_tests.py          # Test runner script
├── test_data_loader.py   # Tests for AmharicDatasetLoader
├── test_preprocessor.py  # Tests for AmharicPreprocessor
└── test_trainer.py       # Tests for UnslothTrainer
```

## Running Tests

### Quick Start

```bash
# Run all tests
python tests/run_tests.py

# Or using unittest directly
python -m unittest discover tests/
```

### Test Runner Options

The `run_tests.py` script provides several options:

```bash
# Run all tests with verbose output
python tests/run_tests.py -v 2

# Run specific test module
python tests/run_tests.py -m test_data_loader

# Run specific test class
python tests/run_tests.py -m test_data_loader -c TestAmharicDatasetLoader

# Run specific test method
python tests/run_tests.py -m test_data_loader -c TestAmharicDatasetLoader -t test_init

# Stop on first failure
python tests/run_tests.py --failfast

# List available test modules
python tests/run_tests.py --list

# Run tests matching a pattern
python tests/run_tests.py -p "test_*loader*.py"
```

### Verbosity Levels

- `-v 0`: Quiet (only show results)
- `-v 1`: Normal (show test names)
- `-v 2`: Verbose (show detailed output) - **Default**

## Test Categories

### Unit Tests

Test individual components in isolation using mocks:

- **test_data_loader.py**: Tests dataset loading, processing, and validation
- **test_preprocessor.py**: Tests text preprocessing, normalization, and formatting
- **test_trainer.py**: Tests model training, saving, and configuration

### Integration Tests

Test components working together (marked with `@unittest.skip` by default):

- Real dataset downloads
- Full preprocessing pipelines
- End-to-end training workflows

## Test Requirements

### Basic Tests

Most tests run with standard dependencies and don't require:
- GPU access
- Internet connection
- Large model downloads

### Integration Tests

Some integration tests require:
- Internet connection (for dataset downloads)
- GPU with CUDA (for model training)
- Additional disk space (for model storage)

These tests are skipped by default but can be enabled by removing the `@unittest.skip` decorator.

## Writing New Tests

### Test File Structure

```python
"""Tests for YourModule"""

import unittest
import tempfile
import shutil
from unittest.mock import patch, MagicMock

# Add src to path
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from your_module import YourClass


class TestYourClass(unittest.TestCase):
    """Test cases for YourClass"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        # Initialize test data
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_your_method(self):
        """Test your method"""
        # Test implementation
        pass


if __name__ == '__main__':
    unittest.main()
```

### Best Practices

1. **Use descriptive test names**: `test_load_dataset_with_valid_config`
2. **Test edge cases**: Empty inputs, invalid configurations, network failures
3. **Use mocks for external dependencies**: APIs, file systems, models
4. **Clean up resources**: Use `setUp()` and `tearDown()` methods
5. **Skip expensive tests**: Use `@unittest.skip()` for GPU/network-dependent tests
6. **Add docstrings**: Explain what each test verifies

### Mocking Guidelines

```python
# Mock external API calls
@patch('your_module.requests.get')
def test_api_call(self, mock_get):
    mock_get.return_value.json.return_value = {'data': 'test'}
    # Test implementation

# Mock file operations
@patch('your_module.open', create=True)
def test_file_operation(self, mock_open):
    mock_open.return_value.__enter__.return_value.read.return_value = 'test data'
    # Test implementation

# Mock heavy computations
@patch('your_module.expensive_function')
def test_with_mock(self, mock_function):
    mock_function.return_value = 'mocked result'
    # Test implementation
```

## Continuous Integration

Tests are designed to run in CI environments:

```yaml
# Example GitHub Actions workflow
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.8
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run tests
      run: |
        python tests/run_tests.py
```

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Make sure you're in the project root
   cd /path/to/amharic-all-dataset-fine-tuing
   python tests/run_tests.py
   ```

2. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **CUDA/GPU Tests Failing**
   ```bash
   # Skip GPU-dependent tests
   python tests/run_tests.py -p "test_*" | grep -v "GPU"
   ```

4. **Network-dependent Tests Failing**
   - Check internet connection
   - Tests may be rate-limited by APIs
   - Integration tests are skipped by default

### Debug Mode

```python
# Add to test for debugging
import logging
logging.basicConfig(level=logging.DEBUG)

# Or use pdb for interactive debugging
import pdb; pdb.set_trace()
```

## Coverage

To run tests with coverage:

```bash
# Install coverage
pip install coverage

# Run tests with coverage
coverage run -m unittest discover tests/
coverage report
coverage html  # Generate HTML report
```

## Contributing

When adding new features:

1. Write tests first (TDD approach)
2. Ensure all existing tests pass
3. Add tests for edge cases
4. Update this README if needed
5. Maintain test coverage above 80%

For questions or issues with tests, please check the main project README or open an issue.