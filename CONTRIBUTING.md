# Contributing

Thanks for your interest. This is a research project, so changes are judged first on whether they keep results honest.

## Ground rules

1. **No look-ahead.** Any new feature must be computable from data with `available_date <= signal date`. Add it to `tests/test_lookahead.py` (truncation and future-perturbation tests).
2. **No survivorship.** New datasets must keep delisted securities and their delisting outcomes.
3. **Count your trials.** A new parameter value you try is a new trial. Add it to `configs/sensitivity.yaml` so the deflated Sharpe ratio accounts for it; never report only the best variant.
4. **Label data honestly.** Never mark synthetic or survivor-only data as `REAL`.
5. **No data in git.** Do not commit market data, credentials or API keys.

## Workflow

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

Optional: run `pip install pre-commit && pre-commit install` once so ruff and basic file checks run on every commit.

Keep pull requests small, describe the research motivation, and update the thesis and README when behaviour changes.
