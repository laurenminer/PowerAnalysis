# PowerAnalysis

Statistical **power analysis** tool driven by a TOML config — estimates power and/or required
sample size for independent, paired, and one-sample t-tests.

## Usage
Edit a config (see `power_config_template.toml`) with your effect size / means, SDs, sample
size, alpha, and test type, then run:

```bash
uv run python power_analysis.py <config.toml>
```

Results are written to `results.toml`.

## Files
- `power_analysis.py` — the analysis (uses `statsmodels` power solvers + `scipy`/`numpy`).
- `power_config_template.toml` — annotated template to copy.
- `power_config_SWF1492.toml`, `test_config.toml` — example configs.
- `results.toml` — last run's output.

## Requirements
`scipy`, `numpy`, `statsmodels`, `toml` (see `pyproject.toml`). Managed with `uv`.
