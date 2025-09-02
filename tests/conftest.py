import pytest
import tempfile
import shutil
import os
import json
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import Mock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def temp_file(temp_dir):
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.touch()
    yield temp_file_path


@pytest.fixture
def sample_json_data():
    """Sample JSON data for testing."""
    return {
        "id": 1,
        "name": "test_sample",
        "code": "def hello():\n    print('Hello, World!')",
        "nl": "A function that prints hello world",
        "path": "test/path.java"
    }


@pytest.fixture
def sample_dataset(temp_dir, sample_json_data):
    """Create a sample dataset file for testing."""
    dataset_file = temp_dir / "sample.dataset"
    with open(dataset_file, 'w') as f:
        json.dump(sample_json_data, f)
    return dataset_file


@pytest.fixture
def mock_model():
    """Mock model for testing without actual PyTorch dependencies."""
    mock = Mock()
    mock.eval.return_value = None
    mock.forward.return_value = Mock()
    return mock


@pytest.fixture
def mock_encoder():
    """Mock encoder for testing."""
    mock = Mock()
    mock.encode.return_value = ([1, 2, 3], [0.1, 0.2, 0.3])
    return mock


@pytest.fixture
def mock_decoder():
    """Mock decoder for testing."""
    mock = Mock()
    mock.decode.return_value = [1, 2, 3, 4]
    return mock


@pytest.fixture
def sample_vocabulary():
    """Sample vocabulary for testing."""
    return {
        'src': {'<pad>': 0, '<unk>': 1, 'def': 2, 'hello': 3, '(': 4, ')': 5, ':': 6},
        'tgt': {'<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3, 'public': 4, 'void': 5, 'main': 6}
    }


@pytest.fixture
def sample_config():
    """Sample configuration for model testing."""
    return {
        'model_type': 'concode',
        'hidden_size': 512,
        'num_layers': 2,
        'dropout': 0.5,
        'learning_rate': 0.001,
        'batch_size': 20,
        'max_seq_length': 100
    }


@pytest.fixture
def mock_statistics():
    """Mock statistics object for testing."""
    mock = Mock()
    mock.start_time = 0
    mock.n_words = 0
    mock.n_correct = 0
    mock.n_src_words = 0
    mock.loss = 0.0
    return mock


@pytest.fixture
def sample_beam_data():
    """Sample data for beam search testing."""
    return {
        'beam_size': 3,
        'max_length': 100,
        'n_best': 1,
        'scores': [0.9, 0.8, 0.7],
        'predictions': [
            [2, 4, 5, 6, 3],
            [2, 4, 7, 6, 3],
            [2, 8, 5, 6, 3]
        ]
    }


@pytest.fixture
def java_code_sample():
    """Sample Java code for testing."""
    return """
public class HelloWorld {
    public static void main(String[] args) {
        System.out.println("Hello, World!");
    }
}
    """


@pytest.fixture
def python_code_sample():
    """Sample Python code for testing."""
    return """
def hello_world():
    print("Hello, World!")
    return "Hello, World!"
    """


@pytest.fixture
def mock_training_data():
    """Mock training data for testing."""
    return {
        'train': [
            {'src': [2, 3, 4, 5], 'tgt': [2, 4, 5, 6, 3], 'id': 1},
            {'src': [2, 7, 4, 5], 'tgt': [2, 8, 5, 6, 3], 'id': 2},
        ],
        'valid': [
            {'src': [2, 9, 4, 5], 'tgt': [2, 10, 5, 6, 3], 'id': 3},
        ]
    }


@pytest.fixture
def capture_output():
    """Fixture to capture stdout/stderr for testing."""
    import sys
    from io import StringIO
    
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    
    captured_out = StringIO()
    captured_err = StringIO()
    
    sys.stdout = captured_out
    sys.stderr = captured_err
    
    yield captured_out, captured_err
    
    sys.stdout = old_stdout
    sys.stderr = old_stderr


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds before each test for reproducibility."""
    import random
    
    random.seed(42)
    
    # Reset numpy seed if available
    try:
        import numpy as np
        np.random.seed(42)
    except ImportError:
        pass
    
    # Reset PyTorch seed if available
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass


@pytest.fixture
def project_root():
    """Get the project root directory."""
    return Path(__file__).parent.parent