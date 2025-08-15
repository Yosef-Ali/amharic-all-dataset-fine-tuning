#!/usr/bin/env python3
"""Test runner for Amharic LLM Fine-tuning project"""

import unittest
import sys
import os
import argparse
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))


def discover_and_run_tests(test_dir=None, pattern='test_*.py', verbosity=2):
    """Discover and run all tests"""
    if test_dir is None:
        test_dir = Path(__file__).parent
    
    # Discover tests
    loader = unittest.TestLoader()
    suite = loader.discover(str(test_dir), pattern=pattern)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result


def run_specific_test(test_module, test_class=None, test_method=None, verbosity=2):
    """Run a specific test module, class, or method"""
    # Import the test module
    module = __import__(test_module)
    
    if test_method and test_class:
        # Run specific test method
        suite = unittest.TestSuite()
        suite.addTest(getattr(module, test_class)(test_method))
    elif test_class:
        # Run specific test class
        suite = unittest.TestLoader().loadTestsFromTestCase(getattr(module, test_class))
    else:
        # Run entire test module
        suite = unittest.TestLoader().loadTestsFromModule(module)
    
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result


def main():
    """Main test runner"""
    parser = argparse.ArgumentParser(description='Run tests for Amharic LLM Fine-tuning project')
    parser.add_argument('--module', '-m', help='Specific test module to run (e.g., test_data_loader)')
    parser.add_argument('--class', '-c', dest='test_class', help='Specific test class to run')
    parser.add_argument('--method', '-t', dest='test_method', help='Specific test method to run')
    parser.add_argument('--pattern', '-p', default='test_*.py', help='Test file pattern (default: test_*.py)')
    parser.add_argument('--verbosity', '-v', type=int, default=2, choices=[0, 1, 2], 
                       help='Test output verbosity (0=quiet, 1=normal, 2=verbose)')
    parser.add_argument('--failfast', '-f', action='store_true', help='Stop on first failure')
    parser.add_argument('--list', '-l', action='store_true', help='List available tests')
    
    args = parser.parse_args()
    
    # Set up test directory
    test_dir = Path(__file__).parent
    
    if args.list:
        # List available tests
        print("Available test modules:")
        for test_file in test_dir.glob('test_*.py'):
            print(f"  - {test_file.stem}")
        return
    
    # Configure unittest
    if args.failfast:
        unittest.TestCase.failfast = True
    
    try:
        if args.module:
            # Run specific module/class/method
            result = run_specific_test(
                args.module, 
                args.test_class, 
                args.test_method, 
                args.verbosity
            )
        else:
            # Run all tests
            result = discover_and_run_tests(
                test_dir, 
                args.pattern, 
                args.verbosity
            )
        
        # Print summary
        print(f"\n{'='*50}")
        print(f"Tests run: {result.testsRun}")
        print(f"Failures: {len(result.failures)}")
        print(f"Errors: {len(result.errors)}")
        print(f"Skipped: {len(result.skipped)}")
        
        if result.failures:
            print("\nFAILURES:")
            for test, traceback in result.failures:
                print(f"  - {test}: {traceback.split('\n')[-2]}")
        
        if result.errors:
            print("\nERRORS:")
            for test, traceback in result.errors:
                print(f"  - {test}: {traceback.split('\n')[-2]}")
        
        # Exit with appropriate code
        if result.failures or result.errors:
            sys.exit(1)
        else:
            print("\nAll tests passed! ✅")
            sys.exit(0)
            
    except ImportError as e:
        print(f"Error importing test module: {e}")
        print("Make sure all dependencies are installed and the module exists.")
        sys.exit(1)
    except Exception as e:
        print(f"Error running tests: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()