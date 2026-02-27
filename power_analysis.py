"""
Power Analysis Tool

Performs statistical power analysis based on configuration file.
Supports independent, paired, and one-sample t-tests.
"""

import toml
import json
import numpy as np
from pathlib import Path
from scipy import stats
from statsmodels.stats.power import tt_ind_solve_power, tt_1samp_solve_power
import warnings


def load_config(config_file: str) -> dict:
    """Load configuration from .toml or .json file"""
    path = Path(config_file)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    if path.suffix == ".toml":
        with open(path) as f:
            return toml.load(f)["power_analysis"]
    elif path.suffix == ".json":
        with open(path) as f:
            return json.load(f)["power_analysis"]
    else:
        raise ValueError("Config must be .toml or .json")


def load_data(data_path: str) -> np.ndarray:
    """Load preliminary data from CSV or JSON"""
    path = Path(data_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    if path.suffix == ".csv":
        return np.loadtxt(path, delimiter=",", skiprows=1)
    elif path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
            return np.array(data)
    else:
        raise ValueError("Data must be .csv or .json")


def power_analysis(config_file: str) -> dict:
    """
    Perform power analysis based on configuration file
    
    Parameters
    ----------
    config_file : str
        Path to .toml or .json configuration file
        
    Returns
    -------
    dict
        Results including calculated parameter and details
    """
    
    # Load configuration
    config = load_config(config_file)
    verbose = config.get("verbose", True)
    
    if verbose:
        print("\n" + "=" * 70)
        print("POWER ANALYSIS")
        print("=" * 70)
        print(f"Config file: {config_file}")
    
    # Extract parameters
    solve_for = config.get("solve_for").lower()
    effect_size = config.get("effect_size")
    alpha = config.get("alpha")
    power = config.get("power")
    sample_size = config.get("sample_size")
    test_type = config.get("test_type").lower()
    alternative = config.get("alternative").lower()
    data_path = config.get("data_path")
    output_file = config.get("output_file")
    
    # Validate inputs
    if solve_for not in ["n", "power", "effect_size"]:
        raise ValueError(f"solve_for must be 'n', 'power', or 'effect_size', got {solve_for}")
    
    if test_type not in ["independent", "paired", "one_sample"]:
        raise ValueError(f"test_type must be 'independent', 'paired', or 'one_sample'")
    
    if alternative not in ["two-sided", "greater", "less"]:
        raise ValueError(f"alternative must be 'two-sided', 'greater', or 'less'")
    
    # Validate that we have the right parameters for what we're solving for
    if solve_for == "n" and (effect_size is None or alpha is None or power is None):
        raise ValueError("To solve for 'n', must provide effect_size, alpha, and power")
    
    if solve_for == "power" and (effect_size is None or alpha is None or sample_size is None):
        raise ValueError("To solve for 'power', must provide effect_size, alpha, and sample_size")
    
    if solve_for == "effect_size" and (alpha is None or power is None or sample_size is None):
        raise ValueError("To solve for 'effect_size', must provide alpha, power, and sample_size")
    
    # Load data if provided (for calculating observed effect size)
    observed_data = None
    if data_path is not None:
        try:
            observed_data = load_data(data_path)
            if verbose:
                print(f"Loaded data from: {data_path}")
        except Exception as e:
            warnings.warn(f"Could not load data: {e}")
    
    # Perform power analysis
    if verbose:
        print(f"\nInput Parameters:")
        print(f"  Solve for: {solve_for}")
        print(f"  Test type: {test_type}")
        print(f"  Alternative: {alternative}")
        if effect_size is not None:
            print(f"  Effect size (Cohen's d): {effect_size}")
        if alpha is not None:
            print(f"  Alpha (α): {alpha}")
        if power is not None:
            print(f"  Power (1-β): {power}")
        if sample_size is not None:
            print(f"  Sample size: {sample_size}")
    
    results = {}
    
    # Convert alternative to statsmodels format
    alt_map = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}
    alt_statsmodels = alt_map[alternative]
    
    try:
        if test_type in ["independent", "paired"]:
            # Use t-test power analysis
            if solve_for == "n":
                n_needed = tt_ind_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=power,
                    alternative=alt_statsmodels
                )
                results["sample_size_per_group"] = int(np.ceil(n_needed))
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Sample size needed = {results['sample_size_per_group']} per group")
                    print(f"{'=' * 70}")
            
            elif solve_for == "power":
                power_result = tt_ind_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    nobs=sample_size,
                    alternative=alt_statsmodels
                )
                results["power"] = power_result
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Statistical power = {power_result:.1%}")
                    print(f"{'=' * 70}")
            
            elif solve_for == "effect_size":
                effect_size_result = tt_ind_solve_power(
                    effect_size=None,
                    alpha=alpha,
                    nobs=sample_size,
                    power=power,
                    alternative=alt_statsmodels
                )
                results["minimum_detectable_effect_size"] = effect_size_result
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Minimum detectable effect size (Cohen's d) = {effect_size_result:.3f}")
                    print(f"{'=' * 70}")
        
        elif test_type == "one_sample":
            # One-sample t-test
            if solve_for == "n":
                n_needed = tt_1samp_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=power,
                    alternative=alt_statsmodels
                )
                results["sample_size"] = int(np.ceil(n_needed))
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Sample size needed = {results['sample_size']}")
                    print(f"{'=' * 70}")
            
            elif solve_for == "power":
                power_result = tt_1samp_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    nobs=sample_size,
                    alternative=alt_statsmodels
                )
                results["power"] = power_result
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Statistical power = {power_result:.1%}")
                    print(f"{'=' * 70}")
            
            elif solve_for == "effect_size":
                effect_size_result = tt_1samp_solve_power(
                    effect_size=None,
                    alpha=alpha,
                    nobs=sample_size,
                    power=power,
                    alternative=alt_statsmodels
                )
                results["minimum_detectable_effect_size"] = effect_size_result
                if verbose:
                    print(f"\n{'=' * 70}")
                    print(f"RESULT: Minimum detectable effect size (Cohen's d) = {effect_size_result:.3f}")
                    print(f"{'=' * 70}")
    
    except Exception as e:
        raise RuntimeError(f"Error during power analysis: {e}")
    
    # Add metadata to results
    results["config"] = {
        "solve_for": solve_for,
        "effect_size": effect_size,
        "alpha": alpha,
        "power": power,
        "sample_size": sample_size,
        "test_type": test_type,
        "alternative": alternative
    }
    
    # Save results if specified
    if output_file:
        save_results(results, output_file, verbose)
    
    if verbose:
        print()
    
    return results


def save_results(results: dict, output_file: str, verbose: bool = True):
    """Save results to file"""
    path = Path(output_file)
    
    try:
        if path.suffix == ".toml":
            with open(path, "w") as f:
                toml.dump({"results": results}, f)
        elif path.suffix == ".json":
            with open(path, "w") as f:
                json.dump({"results": results}, f, indent=2)
        else:
            raise ValueError("Output file must be .toml or .json")
        
        if verbose:
            print(f"Results saved to: {output_file}")
    
    except Exception as e:
        warnings.warn(f"Could not save results: {e}")


def main():
    """Command-line entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Perform power analysis from config file")
    parser.add_argument("config", help="Path to .toml or .json config file")
    args = parser.parse_args()
    
    power_analysis(args.config)


if __name__ == "__main__":
    main()
