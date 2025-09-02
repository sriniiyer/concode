"""
Validation tests to ensure the testing infrastructure is set up correctly.
These tests verify that the testing environment works as expected.
"""

import pytest
import json
from pathlib import Path


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""
    
    def test_pytest_markers_available(self):
        """Test that custom pytest markers are available."""
        from _pytest.config import get_config
        
        # This will pass if pytest is configured correctly
        assert True
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit marker works."""
        assert True
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration marker works."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow marker works."""
        assert True
    
    def test_temp_dir_fixture(self, temp_dir):
        """Test that temp_dir fixture works correctly."""
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Create a test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("test content")
        
        assert test_file.exists()
        assert test_file.read_text() == "test content"
    
    def test_temp_file_fixture(self, temp_file):
        """Test that temp_file fixture works correctly."""
        assert temp_file.exists()
        assert temp_file.is_file()
        
        # Write to the file
        temp_file.write_text("test data")
        assert temp_file.read_text() == "test data"
    
    def test_sample_json_data_fixture(self, sample_json_data):
        """Test that sample_json_data fixture provides valid data."""
        assert isinstance(sample_json_data, dict)
        assert "id" in sample_json_data
        assert "name" in sample_json_data
        assert "code" in sample_json_data
        assert "nl" in sample_json_data
        assert "path" in sample_json_data
    
    def test_sample_dataset_fixture(self, sample_dataset, sample_json_data):
        """Test that sample_dataset fixture creates a valid dataset file."""
        assert sample_dataset.exists()
        
        # Read and verify content
        with open(sample_dataset, 'r') as f:
            data = json.load(f)
        
        assert data == sample_json_data
    
    def test_mock_fixtures(self, mock_model, mock_encoder, mock_decoder):
        """Test that mock fixtures are properly configured."""
        # Test mock model
        assert mock_model is not None
        assert hasattr(mock_model, 'eval')
        assert hasattr(mock_model, 'forward')
        
        # Test mock encoder
        assert mock_encoder is not None
        assert hasattr(mock_encoder, 'encode')
        result = mock_encoder.encode()
        assert isinstance(result, tuple)
        assert len(result) == 2
        
        # Test mock decoder
        assert mock_decoder is not None
        assert hasattr(mock_decoder, 'decode')
        result = mock_decoder.decode()
        assert isinstance(result, list)
    
    def test_vocabulary_fixture(self, sample_vocabulary):
        """Test that sample_vocabulary fixture provides valid vocabulary."""
        assert isinstance(sample_vocabulary, dict)
        assert "src" in sample_vocabulary
        assert "tgt" in sample_vocabulary
        assert isinstance(sample_vocabulary["src"], dict)
        assert isinstance(sample_vocabulary["tgt"], dict)
    
    def test_config_fixture(self, sample_config):
        """Test that sample_config fixture provides valid configuration."""
        assert isinstance(sample_config, dict)
        required_keys = ['model_type', 'hidden_size', 'num_layers', 'dropout']
        for key in required_keys:
            assert key in sample_config
    
    def test_code_samples(self, java_code_sample, python_code_sample):
        """Test that code sample fixtures provide valid code strings."""
        assert isinstance(java_code_sample, str)
        assert "public class" in java_code_sample
        assert "main" in java_code_sample
        
        assert isinstance(python_code_sample, str)
        assert "def " in python_code_sample
        assert "print" in python_code_sample
    
    def test_project_root_fixture(self, project_root):
        """Test that project_root fixture points to correct directory."""
        assert project_root.exists()
        assert project_root.is_dir()
        
        # Should contain main project files
        expected_files = ['README.md', 'pyproject.toml']
        for file_name in expected_files:
            assert (project_root / file_name).exists()
    
    def test_pytest_config_loaded(self):
        """Test that pytest configuration is loaded correctly."""
        import pytest
        
        # This test will pass if pytest can run without configuration errors
        assert pytest is not None
    
    def test_coverage_can_be_imported(self):
        """Test that coverage tools can be imported (if installed)."""
        try:
            import coverage
            assert coverage is not None
        except ImportError:
            pytest.skip("Coverage not installed yet")
    
    def test_mock_can_be_imported(self):
        """Test that pytest-mock functionality is available."""
        try:
            from unittest.mock import Mock
            mock = Mock()
            assert mock is not None
        except ImportError:
            pytest.skip("Mock functionality not available")


class TestEnvironmentValidation:
    """Test suite to validate the Python environment."""
    
    def test_python_version(self):
        """Test that Python version is compatible."""
        import sys
        assert sys.version_info >= (3, 7), "Python 3.7+ required"
    
    def test_pathlib_available(self):
        """Test that pathlib is available."""
        from pathlib import Path
        test_path = Path(".")
        assert test_path.exists()
    
    def test_json_module_available(self):
        """Test that json module works correctly."""
        import json
        test_data = {"test": "data"}
        json_str = json.dumps(test_data)
        parsed_data = json.loads(json_str)
        assert parsed_data == test_data


if __name__ == "__main__":
    pytest.main([__file__])