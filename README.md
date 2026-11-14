# ajan-ordusu

Script-based market research toolkit for BIST and Nasdaq: data fetching, price-action/SMC analysis, walk-forward backtests, a momentum screener and paper-trading tracking. Bots run as plain scripts with hard risk limits (mandatory stop, max 1% risk per trade, daily loss cap). Paper trading only.

## Run
    uv sync
    uv run python -m market fetch [SYM ...]
    uv run python -m market analyze [SYM ...]
    uv run python -m market momentum
    uv run pytest

Market data (data/) is downloaded on first run; it is not stored in the repo.
