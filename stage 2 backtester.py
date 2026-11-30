"""
Stage 2: Signals and Backtester
Thesis-to-Decision Market-Neutral Research

This script:
- Loads cached price data created by Stage 1
- Forms candidate market-neutral pairs
- Tests statistical relationships
- Calculates spreads and hedge ratios
- Applies transaction costs, borrow cost, and financing spread
- Runs a basic event-aware backtest
- Calculates full-period and rolling Sharpe ratios
- Saves candidate statistics, returns, NAV, trades, and performance

This stage does NOT:
- Make final investment decisions
- Enter the thesis book automatically
- Execute real trades
- Prove that an edge is real
- Replace fundamental investment judgment

Run:
python stage2_signals_backtester.py
"""

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from dotenv import load_dotenv
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "uk_financials.yaml"
ENV_PATH = ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


DEFAULT_CONFIG = {
    "market": "UK",
    "currency": "GBP",
    "paper_nav": 100000,
    "data": {
        "price_source": "yfinance",
        "price_source_usage": "research_only",
        "cache_dir": "data/cache",
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "snapshot_dir": "data/snapshots",
        "max_stale_days": 3,
        "minimum_history_days": 504,
    },
    "signals": {
        "entry_z_score": 2.0,
        "exit_z_score": 0.5,
        "stop_loss_z_score": 3.5,
        "minimum_history_days": 252,
        "maximum_pairs": 5,
        "adf_p_value_maximum": 0.10,
        "minimum_correlation": 0.50,
        "minimum_half_life_days": 5,
        "maximum_half_life_days": 60,
        "rolling_window_days": 60,
    },
    "backtest": {
        "initial_date": "2023-01-01",
        "cost_bps_per_side": 10,
        "borrow_cost_annual": 0.03,
        "financing_spread_annual": 0.01,
        "risk_free_rate_annual": 0.04,
    },
    "risk": {
        "max_concurrent_pairs": 5,
        "max_gross_exposure_per_pair": 0.10,
        "max_total_gross_exposure": 0.50,
        "max_net_exposure": 0.02,
        "max_portfolio_beta": 0.05,
        "max_single_name_exposure": 0.05,
        "max_subindustry_gross_exposure": 0.30,
        "daily_loss_reduce_entries": 0.01,
        "daily_loss_stop_new_entries": 0.02,
        "soft_drawdown": 0.05,
        "hard_drawdown": 0.10,
    },
    "tickers": [
        "HSBA.L",
        "BARC.L",
        "LLOY.L",
        "NWG.L",
        "STAN.L",
    ],
}


def load_config():
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        for key, value in DEFAULT_CONFIG.items():
            if key not in config:
                config[key] = value

        return config

    return DEFAULT_CONFIG


def configure_logging():
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("market_neutral_research")

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(
        log_dir / "stage2_signals_backtester.log"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def calculate_file_hash(file_path):
    hasher = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def clean_yfinance_dataframe(dataframe, ticker, config):
    if dataframe.empty:
        raise ValueError(f"No price data returned for {ticker}")

    if isinstance(dataframe.columns, pd.MultiIndex):
        dataframe.columns = dataframe.columns.get_level_values(0)

    dataframe = dataframe.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )

    required_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required price columns for {ticker}: "
            f"{missing_columns}"
        )

    dataframe.index.name = "date"
    dataframe = dataframe.reset_index()

    dataframe["date"] = pd.to_datetime(dataframe["date"])
    dataframe["ticker"] = ticker
    dataframe["currency"] = config["currency"]
    dataframe["source"] = config["data"]["price_source"]
    dataframe["usage"] = config["data"]["price_source_usage"]

    dataframe = dataframe.sort_values("date").drop_duplicates(
        subset=["date"],
        keep="last",
    )

    dataframe = dataframe.dropna(
        subset=[
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    )

    if dataframe.empty:
        raise ValueError(f"No valid price rows returned for {ticker}")

    return dataframe


def load_or_download_prices(ticker, config, logger):
    cache_dir = ROOT / config["data"]["cache_dir"]
    snapshot_dir = ROOT / config["data"]["snapshot_dir"]

    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    cache_path = cache_dir / f"{ticker.replace('.', '_')}_prices.parquet"

    if cache_path.exists():
        logger.info(f"Loading cached prices for {ticker}")
        return pd.read_parquet(cache_path)

    logger.info(f"Downloading prices for {ticker}")

    raw_dataframe = yf.download(
        ticker,
        start=config["backtest"]["initial_date"],
        end=datetime.today().strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )

    dataframe = clean_yfinance_dataframe(
        dataframe=raw_dataframe,
        ticker=ticker,
        config=config,
    )

    dataframe.to_parquet(cache_path, index=False)

    provenance = {
        "dataset_name": f"{ticker}_prices",
        "ticker": ticker,
        "source": "Yahoo Finance",
        "source_url": "https://finance.yahoo.com",
        "usage": config["data"]["price_source_usage"],
        "license_status": (
            "Research-only; verify terms before redistribution"
        ),
        "pull_timestamp": datetime.now(timezone.utc).isoformat(),
        "transformation_version": "1.0",
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "file_hash": calculate_file_hash(cache_path),
        "notes": "Daily OHLCV price history",
    }

    provenance_path = snapshot_dir / f"{ticker}_prices_provenance.json"

    with provenance_path.open("w", encoding="utf-8") as file:
        json.dump(provenance, file, indent=4)

    return dataframe


def load_price_universe(config, logger):
    price_data = {}

    for ticker in config["tickers"]:
        try:
            price_data[ticker] = load_or_download_prices(
                ticker=ticker,
                config=config,
                logger=logger,
            )
        except Exception as error:
            logger.error(f"Failed to load {ticker}: {error}")

    return price_data


def align_close_prices(
    first_prices,
    second_prices,
    first_ticker,
    second_ticker,
):
    first_close = first_prices.set_index("date")["close"]
    second_close = second_prices.set_index("date")["close"]

    aligned = pd.concat(
        [first_close, second_close],
        axis=1,
    ).dropna()

    aligned.columns = [first_ticker, second_ticker]

    return aligned


def calculate_correlation(aligned):
    if len(aligned) < 30:
        return np.nan

    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def run_adf_test(series):
    series = series.dropna()

    if len(series) < 30:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
        }

    try:
        result = adfuller(series, autolag="AIC")

        return {
            "statistic": float(result[0]),
            "p_value": float(result[1]),
        }
    except Exception:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
        }


def run_kpss_test(series):
    series = series.dropna()

    if len(series) < 30:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
        }

    try:
        result = kpss(series, regression="c", nlags="auto")

        return {
            "statistic": float(result[0]),
            "p_value": float(result[1]),
        }
    except Exception:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
        }


def calculate_ols_hedge_ratio(dependent_prices, independent_prices):
    combined = pd.concat(
        [dependent_prices, independent_prices],
        axis=1,
    ).dropna()

    if len(combined) < 60:
        return {
            "hedge_ratio": np.nan,
            "r_squared": np.nan,
        }

    dependent = combined.iloc[:, 0]
    independent = combined.iloc[:, 1]

    try:
        model = OLS(
            dependent,
            add_constant(independent),
        ).fit()

        return {
            "hedge_ratio": float(model.params.iloc[1]),
            "r_squared": float(model.rsquared),
        }
    except Exception:
        return {
            "hedge_ratio": np.nan,
            "r_squared": np.nan,
        }


def calculate_half_life(spread):
    spread = spread.dropna()

    if len(spread) < 60:
        return np.nan

    lagged_spread = spread.shift(1).dropna()
    current_spread = spread.loc[lagged_spread.index]

    delta_spread = current_spread - lagged_spread

    try:
        model = OLS(
            delta_spread,
            add_constant(lagged_spread),
        ).fit()

        beta = float(model.params.iloc[1])
    except Exception:
        return np.nan

    if beta >= 0:
        return np.nan

    return float(-np.log(2) / beta)


@dataclass
class PairCandidate:
    long_ticker: str
    short_ticker: str
    correlation: float
    hedge_ratio: float
    r_squared: float
    adf_p_value: float
    kpss_p_value: float
    half_life_days: float
    spread_mean: float
    spread_standard_deviation: float
    current_z_score: float
    passed_filters: bool
    rejection_reasons: list


def evaluate_pair(
    first_ticker,
    second_ticker,
    first_prices,
    second_prices,
    config,
):
    signals = config["signals"]

    aligned = align_close_prices(
        first_prices=first_prices,
        second_prices=second_prices,
        first_ticker=first_ticker,
        second_ticker=second_ticker,
    )

    correlation = calculate_correlation(aligned)

    hedge_result = calculate_ols_hedge_ratio(
        dependent_prices=aligned.iloc[:, 0],
        independent_prices=aligned.iloc[:, 1],
    )

    hedge_ratio = hedge_result["hedge_ratio"]

    if pd.isna(hedge_ratio):
        spread = pd.Series(dtype=float)
    else:
        spread = (
            aligned.iloc[:, 0]
            - hedge_ratio * aligned.iloc[:, 1]
        )

    adf_result = run_adf_test(spread)
    kpss_result = run_kpss_test(spread)
    half_life = calculate_half_life(spread)

    if spread.empty:
        spread_mean = np.nan
        spread_std = np.nan
        current_z_score = np.nan
    else:
        spread_mean = float(spread.mean())
        spread_std = float(spread.std())

        if pd.isna(spread_std) or spread_std == 0:
            current_z_score = np.nan
        else:
            current_z_score = float(
                (spread.iloc[-1] - spread_mean) / spread_std
            )

    rejection_reasons = []

    if (
        pd.isna(correlation)
        or correlation < signals["minimum_correlation"]
    ):
        rejection_reasons.append("Correlation below minimum")

    if pd.isna(hedge_ratio):
        rejection_reasons.append("Hedge ratio unavailable")

    if (
        pd.isna(adf_result["p_value"])
        or adf_result["p_value"] > signals["adf_p_value_maximum"]
    ):
        rejection_reasons.append(
            "ADF test does not support mean reversion"
        )

    if pd.isna(half_life):
        rejection_reasons.append("Half-life unavailable")

    elif (
        half_life < signals["minimum_half_life_days"]
        or half_life > signals["maximum_half_life_days"]
    ):
        rejection_reasons.append("Half-life outside acceptable range")

    if len(aligned) < signals["minimum_history_days"]:
        rejection_reasons.append("Insufficient aligned history")

    passed_filters = len(rejection_reasons) == 0

    return PairCandidate(
        long_ticker=first_ticker,
        short_ticker=second_ticker,
        correlation=correlation,
        hedge_ratio=hedge_ratio,
        r_squared=hedge_result["r_squared"],
        adf_p_value=adf_result["p_value"],
        kpss_p_value=kpss_result["p_value"],
        half_life_days=half_life,
        spread_mean=spread_mean,
        spread_standard_deviation=spread_std,
        current_z_score=current_z_score,
        passed_filters=passed_filters,
        rejection_reasons=rejection_reasons,
    )


def generate_pair_candidates(price_data, config, logger):
    tickers = list(price_data.keys())
    candidates = []

    for index, first_ticker in enumerate(tickers):
        for second_ticker in tickers[index + 1:]:
            logger.info(
                f"Evaluating pair: {first_ticker} / {second_ticker}"
            )

            candidate = evaluate_pair(
                first_ticker=first_ticker,
                second_ticker=second_ticker,
                first_prices=price_data[first_ticker],
                second_prices=price_data[second_ticker],
                config=config,
            )

            candidates.append(candidate)

    return candidates


class PairBacktester:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.paper_nav = config["paper_nav"]

        self.cost_bps_per_side = config["backtest"]["cost_bps_per_side"]
        self.borrow_cost_annual = config["backtest"]["borrow_cost_annual"]
        self.financing_spread_annual = config["backtest"][
            "financing_spread_annual"
        ]
        self.risk_free_rate_annual = config["backtest"][
            "risk_free_rate_annual"
        ]

    def calculate_transaction_cost(self, gross_exposure):
        return gross_exposure * (self.cost_bps_per_side / 10000)

    def calculate_daily_carry_cost(self, gross_exposure):
        return (
            gross_exposure
            * (self.borrow_cost_annual + self.financing_spread_annual)
            / 252
        )

    def backtest_pair(self, candidate, first_prices, second_prices):
        signals = self.config["signals"]

        aligned = align_close_prices(
            first_prices=first_prices,
            second_prices=second_prices,
            first_ticker=candidate.long_ticker,
            second_ticker=candidate.short_ticker,
        )

        if candidate.hedge_ratio is None or pd.isna(
            candidate.hedge_ratio
        ):
            return {
                "candidate": candidate,
                "returns": pd.Series(dtype=float, name="strategy_return"),
                "nav": pd.Series(dtype=float, name="paper_nav"),
                "trades": pd.DataFrame(),
            }

        spread = (
            aligned.iloc[:, 0]
            - candidate.hedge_ratio * aligned.iloc[:, 1]
        )

        rolling_mean = spread.shift(1).rolling(
            window=signals["rolling_window_days"],
            min_periods=30,
        ).mean()

        rolling_std = spread.shift(1).rolling(
            window=signals["rolling_window_days"],
            min_periods=30,
        ).std()

        z_score = (spread - rolling_mean) / rolling_std

        position = 0
        trade_records = []
        strategy_returns = []

        gross_exposure = self.config["risk"][
            "max_gross_exposure_per_pair"
        ]

        daily_carry_cost = self.calculate_daily_carry_cost(
            gross_exposure=gross_exposure
        )

        transaction_cost = self.calculate_transaction_cost(
            gross_exposure=gross_exposure
        )

        for current_date in aligned.index:
            current_z = z_score.loc[current_date]

            if pd.isna(current_z):
                strategy_returns.append(0.0)
                continue

            daily_return = 0.0
            trade_executed = False

            if position != 0:
                previous_position = aligned.index.get_loc(current_date) - 1

                if previous_position >= 0:
                    previous_date = aligned.index[previous_position]

                    long_return = (
                        aligned.loc[current_date, candidate.long_ticker]
                        / aligned.loc[
                            previous_date,
                            candidate.long_ticker,
                        ]
                        - 1
                    )

                    short_return = (
                        aligned.loc[current_date, candidate.short_ticker]
                        / aligned.loc[
                            previous_date,
                            candidate.short_ticker,
                        ]
                        - 1
                    )

                    if position == 1:
                        daily_return = gross_exposure * (
                            long_return
                            - candidate.hedge_ratio * short_return
                        )

                    elif position == -1:
                        daily_return = gross_exposure * (
                            -long_return
                            + candidate.hedge_ratio * short_return
                        )

                    daily_return -= daily_carry_cost

            if position == 0:
                if current_z <= -signals["entry_z_score"]:
                    position = 1
                    trade_executed = True

                    trade_records.append(
                        {
                            "date": current_date,
                            "action": "ENTER_LONG_SPREAD",
                            "long_ticker": candidate.long_ticker,
                            "short_ticker": candidate.short_ticker,
                            "z_score": current_z,
                            "hedge_ratio": candidate.hedge_ratio,
                            "transaction_cost": transaction_cost,
                        }
                    )

                elif current_z >= signals["entry_z_score"]:
                    position = -1
                    trade_executed = True

                    trade_records.append(
                        {
                            "date": current_date,
                            "action": "ENTER_SHORT_SPREAD",
                            "long_ticker": candidate.long_ticker,
                            "short_ticker": candidate.short_ticker,
                            "z_score": current_z,
                            "hedge_ratio": candidate.hedge_ratio,
                            "transaction_cost": transaction_cost,
                        }
                    )

            elif position == 1:
                if (
                    current_z >= -signals["exit_z_score"]
                    or current_z <= -signals["stop_loss_z_score"]
                ):
                    position = 0
                    trade_executed = True

                    trade_records.append(
                        {
                            "date": current_date,
                            "action": "EXIT_LONG_SPREAD",
                            "long_ticker": candidate.long_ticker,
                            "short_ticker": candidate.short_ticker,
                            "z_score": current_z,
                            "hedge_ratio": candidate.hedge_ratio,
                            "transaction_cost": transaction_cost,
                        }
                    )

            elif position == -1:
                if (
                    current_z <= signals["exit_z_score"]
                    or current_z >= signals["stop_loss_z_score"]
                ):
                    position = 0
                    trade_executed = True

                    trade_records.append(
                        {
                            "date": current_date,
                            "action": "EXIT_SHORT_SPREAD",
                            "long_ticker": candidate.long_ticker,
                            "short_ticker": candidate.short_ticker,
                            "z_score": current_z,
                            "hedge_ratio": candidate.hedge_ratio,
                            "transaction_cost": transaction_cost,
                        }
                    )

            if trade_executed:
                daily_return -= transaction_cost

            strategy_returns.append(daily_return)

        returns = pd.Series(
            strategy_returns,
            index=aligned.index,
            name="strategy_return",
        )

        nav = (1 + returns).cumprod() * self.paper_nav
        nav.name = "paper_nav"

        trades = pd.DataFrame(trade_records)

        return {
            "candidate": candidate,
            "returns": returns,
            "nav": nav,
            "trades": trades,
        }


def annualized_sharpe(
    returns,
    risk_free_rate=0.0,
    periods_per_year=252,
):
    returns = returns.dropna()

    if len(returns) < 2:
        return np.nan

    excess_returns = returns - risk_free_rate / periods_per_year

    volatility = excess_returns.std(ddof=1)

    if pd.isna(volatility) or volatility == 0:
        return np.nan

    return float(
        excess_returns.mean()
        / volatility
        * np.sqrt(periods_per_year)
    )


def rolling_sharpe(returns, window, risk_free_rate=0.0):
    if returns.empty:
        return pd.Series(dtype=float)

    return returns.rolling(window).apply(
        lambda values: annualized_sharpe(
            pd.Series(values),
            risk_free_rate=risk_free_rate,
        ),
        raw=False,
    )


def maximum_drawdown(nav):
    if nav.empty:
        return np.nan

    running_max = nav.cummax()
    drawdown = nav / running_max - 1

    return float(drawdown.min())


def calculate_performance(returns, nav, config):
    risk_free_rate = config["backtest"]["risk_free_rate_annual"]

    if returns.empty or nav.empty:
        return {}

    rolling_60 = rolling_sharpe(
        returns,
        window=60,
        risk_free_rate=risk_free_rate,
    )

    rolling_126 = rolling_sharpe(
        returns,
        window=126,
        risk_free_rate=risk_free_rate,
    )

    rolling_252 = rolling_sharpe(
        returns,
        window=252,
        risk_free_rate=risk_free_rate,
    )

    return {
        "full_period_sharpe": annualized_sharpe(
            returns,
            risk_free_rate=risk_free_rate,
        ),
        "rolling_sharpe_60d": (
            rolling_60.iloc[-1] if not rolling_60.empty else np.nan
        ),
        "rolling_sharpe_126d": (
            rolling_126.iloc[-1] if not rolling_126.empty else np.nan
        ),
        "rolling_sharpe_252d": (
            rolling_252.iloc[-1] if not rolling_252.empty else np.nan
        ),
        "annualized_return": (1 + returns.mean()) ** 252 - 1,
        "annualized_volatility": returns.std(ddof=1) * np.sqrt(252),
        "maximum_drawdown": maximum_drawdown(nav),
        "win_rate": float((returns > 0).mean()),
        "total_return": float(nav.iloc[-1] / config["paper_nav"] - 1),
    }


def main():
    config = load_config()
    logger = configure_logging()

    logger.info("Starting Stage 2: Signals and Backtester")
    logger.info(
        "This stage produces research signals and backtests only. "
        "It does not make investment decisions."
    )

    price_data = load_price_universe(
        config=config,
        logger=logger,
    )

    if len(price_data) < 2:
        logger.error(
            "At least two tickers with valid price data are required"
        )
        return

    candidates = generate_pair_candidates(
        price_data=price_data,
        config=config,
        logger=logger,
    )

    candidate_records = []

    for candidate in candidates:
        candidate_records.append(
            {
                "long_ticker": candidate.long_ticker,
                "short_ticker": candidate.short_ticker,
                "correlation": candidate.correlation,
                "hedge_ratio": candidate.hedge_ratio,
                "r_squared": candidate.r_squared,
                "adf_p_value": candidate.adf_p_value,
                "kpss_p_value": candidate.kpss_p_value,
                "half_life_days": candidate.half_life_days,
                "spread_mean": candidate.spread_mean,
                "spread_standard_deviation": (
                    candidate.spread_standard_deviation
                ),
                "current_z_score": candidate.current_z_score,
                "passed_filters": candidate.passed_filters,
                "rejection_reasons": "; ".join(
                    candidate.rejection_reasons
                ),
            }
        )

    candidates_dataframe = pd.DataFrame(candidate_records)

    processed_dir = ROOT / config["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = processed_dir / "stage_2_pair_candidates.csv"
    candidates_dataframe.to_csv(candidates_path, index=False)

    logger.info(f"Pair candidates saved to {candidates_path}")

    backtester = PairBacktester(
        config=config,
        logger=logger,
    )

    backtest_results = []

    for candidate in candidates:
        if not candidate.passed_filters:
            continue

        logger.info(
            f"Backtesting pair: "
            f"{candidate.long_ticker} / {candidate.short_ticker}"
        )

        result = backtester.backtest_pair(
            candidate=candidate,
            first_prices=price_data[candidate.long_ticker],
            second_prices=price_data[candidate.short_ticker],
        )

        if result["returns"].empty:
            continue

        performance = calculate_performance(
            returns=result["returns"],
            nav=result["nav"],
            config=config,
        )

        pair_id = (
            f"{candidate.long_ticker.replace('.', '_')}_"
            f"{candidate.short_ticker.replace('.', '_')}"
        )

        returns_path = processed_dir / f"{pair_id}_returns.csv"
        nav_path = processed_dir / f"{pair_id}_nav.csv"
        trades_path = processed_dir / f"{pair_id}_trades.csv"

        result["returns"].to_csv(returns_path)
        result["nav"].to_csv(nav_path)

        if not result["trades"].empty:
            result["trades"].to_csv(trades_path, index=False)

        backtest_results.append(
            {
                "pair_id": pair_id,
                "long_ticker": candidate.long_ticker,
                "short_ticker": candidate.short_ticker,
                **performance,
                "number_of_trades": len(result["trades"]),
            }
        )

    backtest_dataframe = pd.DataFrame(backtest_results)

    backtest_path = processed_dir / "stage_2_backtest_results.csv"

    if not backtest_dataframe.empty:
        backtest_dataframe.to_csv(backtest_path, index=False)
    else:
        logger.warning(
            "No pairs passed the Stage 2 filters. "
            "This is a valid research outcome."
        )

    logger.info(f"Backtest results saved to {backtest_path}")
    logger.info("Stage 2 complete")

    print("
Stage 2 complete.")
    print(f"Pair candidates: {candidates_path}")
    print(f"Backtest results: {backtest_path}")


if __name__ == "__main__":
    main()
