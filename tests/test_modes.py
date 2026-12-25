import os
import numpy as np
import pytest
import tempfile
import shutil
from datetime import datetime
import glob

from src.data.dataset import ElectionDataset
from src.main import build_parser, fit_model, load_model, cross_validate

@pytest.fixture
def test_args():
    """Create a temporary directory and basic args for testing"""
    # Create a temporary directory
    temp_dir = tempfile.mkdtemp()
    
    # Basic args that all tests will use - use minimal values. They come from the command line's own
    # parser, so an option the modes read and the command line does not have fails here too.
    args = build_parser().parse_args([
        '--mode', 'train',
        '--election-date', '2024-03-10',
        '--draws', '1',  # Absolute minimum for testing
        '--tune', '1',   # Absolute minimum for testing
        '--chains', '1',
        '--output-dir', os.path.join(temp_dir, 'run'),
    ])
    
    yield args
    
    # Cleanup after tests
    shutil.rmtree(temp_dir)

@pytest.mark.optional
def test_fit_mode(test_args):
    """Test that fit mode runs without errors"""
    test_args.mode = 'train'
    
    # Run fit_model
    model = fit_model(test_args)
    
    # Basic assertions
    assert model is not None
    assert model.trace is not None
    
    # Look for trace.zarr in any subdirectory of the output_dir
    trace_paths = glob.glob(os.path.join(test_args.output_dir, '**/trace.zarr'), recursive=True)
    assert len(trace_paths) > 0, f"No trace.zarr found in any subdirectory of {test_args.output_dir}"

@pytest.mark.optional
def test_load_mode(test_args):
    """Test that load mode runs without errors"""
    # First fit a model to load
    test_args.mode = 'train'
    fitted_model = fit_model(test_args)
    assert fitted_model is not None
    
    # A run given an --output-dir is written straight into it
    assert os.path.exists(os.path.join(test_args.output_dir, 'trace.zarr'))
    
    # Now test loading from it, as viz, diagnose and predict do
    loaded_model = load_model(test_args, test_args.output_dir)
    
    # Basic assertions
    assert loaded_model is not None
    assert loaded_model.model_instance is not None
    
    # Every draw comes back as it was saved; the PyMC model is only built again to fit
    saved = fitted_model.trace.posterior
    assert set(loaded_model.trace.posterior.data_vars) == set(saved.data_vars)
    for name in saved.data_vars:
        np.testing.assert_array_equal(loaded_model.trace.posterior[name].values, saved[name].values, err_msg=name)

@pytest.mark.optional
def test_cross_validate_mode(test_args):
    """Test that cross-validation mode runs without errors, with minimal model fitting"""
    test_args.mode = 'cross-validate'
    
    # Make cross-validation even faster by using an absolute minimum
    test_args.draws = 1
    test_args.tune = 1
    
    # Run cross-validation
    cv_results = cross_validate(test_args)
    
    # Basic assertions
    assert [r['election_date'] for r in cv_results] == ElectionDataset.historical_election_dates
    assert {r['status'] for r in cv_results} == {'completed'}, cv_results
    assert os.path.exists(os.path.join(test_args.output_dir, 'cross_validation'))
    assert os.path.exists(os.path.join(test_args.output_dir, 'cross_validation', 'cross_validation_results.csv'))

def test_all_modes_sequential(test_args):
    """Test all modes in sequence to ensure they work together"""
    # Use minimalist settings
    test_args.draws = 1
    test_args.tune = 1
    
    # 1. First fit a model
    test_args.mode = 'train'
    fitted_model = fit_model(test_args)
    assert fitted_model is not None
    
    # A run given an --output-dir is written straight into it
    assert os.path.exists(os.path.join(test_args.output_dir, 'trace.zarr'))
    
    # 2. Then load it, as viz, diagnose and predict do
    loaded_model = load_model(test_args, test_args.output_dir)
    assert loaded_model is not None
    assert loaded_model.trace is not None
    
    # 3. Finally run cross-validation
    test_args.mode = 'cross-validate'
    cv_results = cross_validate(test_args)
    # cross_validate returns [] when it stops, and marks an election it could not fit as failed
    assert [r['election_date'] for r in cv_results] == ElectionDataset.historical_election_dates
    assert {r['status'] for r in cv_results} == {'completed'}, cv_results
