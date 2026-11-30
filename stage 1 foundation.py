"""
Stage 1: Foundation
Thesis-to-Decision Market-Neutral Research

This script builds the foundation layer:
- Loads configuration
- Creates required folders
- Downloads and caches research-only price data
- Validates data quality
- Records data provenance
- Handles corporate-action validation
- Creates a research knowledge memory

This stage does NOT:
- Select trades
- Generate signals
- Calculate a strategy Sharpe
- Execute paper trades
- Make investment decisions

Run:
python stage1_foundation.py
"""

import hashlib
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "uk_financials.yaml"
ENV_PATH = ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


DEFAULT_CONFIG = {
    "market": "UK",
    "currency": "GBP",
    "paper_nav": 100000,
    "universe": {
        "sectors": [
            "Banks",
            "Insurance",
            "Asset Management",
            "Diversified Financials",
        ],
        "minimum_market_cap_gbp": 500000000,
        "minimum_average_daily_value_gbp": 1000000,
        "minimum_price": 1.0,
        "require_shortability": True,
        "max_universe_size": 80,
    },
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
    "corporate_actions": {
        "adjust_for_splits": True,
        "adjust_for_dividends": True,
        "require_action_log": True,
    },
    "filings": {
        "sec_edgar_enabled": False,
        "uk_filings_enabled": False,
        "user_agent_env_var": "SEC_USER_AGENT",
    },
    "research": {
        "knowledge_memory_path": "data/research_knowledge_memory.parquet",
    },
    "tickers": [
        "HSBA.L",
        "BARC.L",
        "LLOY.L",
        "NWG.L",
        "STAN.L",
    ],
    "start_date": "2022-01-01",
    "end_date": "2026-11-30",
}


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        for key, value in DEFAULT_CONFIG.items():
            if key not in config:
                config[key] = value

        return config

    return DEFAULT_CONFIG


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def configure_logging() -> logging.Logger:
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

    file_handler = logging.FileHandler(log_dir / "stage1_foundation.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Data provenance
# ---------------------------------------------------------------------------

@dataclass
class DataProvenance:
    dataset_name: str
    ticker: str
    source: str
    source_url: str
    usage: str
    license_status: str
    pull_timestamp: str
    transformation_version: str
    row_count: int
    column_count: int
    file_hash: str
    notes: str


def calculate_file_hash(file_path: Path) -> str:
    hasher = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def create_provenance(
    dataset_name: str,
    ticker: str,
    source: str,
    source_url: str,
    usage: str,
    license_status: str,
    file_path: Path,
    notes: str,
) -> DataProvenance:
    dataframe = pd.read_parquet(file_path)

    return DataProvenance(
        dataset_name=dataset_name,
        ticker=ticker,
        source=source,
        source_url=source_url,
        usage=usage,
        license_status=license_status,
        pull_timestamp=datetime.now(timezone.utc).isoformat(),
        transformation_version="1.0",
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        file_hash=calculate_file_hash(file_path),
        notes=notes,
    )


def save_provenance(
    provenance: DataProvenance,
    snapshot_dir: Path,
) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    output_path = snapshot_dir / f"{provenance.dataset_name}_provenance.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(provenance), file, indent=4)

    return output_path


# ---------------------------------------------------------------------------
# Price loader
# ---------------------------------------------------------------------------

class PriceLoader:
    def __init__(self, config: dict):
        self.config = config
        self.cache_dir = ROOT / config["data"]["cache_dir"]
        self.raw_dir = ROOT / config["data"]["raw_dir"]
        self.snapshot_dir = ROOT / config["data"]["snapshot_dir"]

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

    def load_prices(self, ticker: str) -> pd.DataFrame:
        cache_path = self.cache_dir / f"{ticker.replace('.', '_')}_prices.parquet"

        if cache_path.exists():
            return pd.read_parquet(cache_path)

        dataframe = yf.download(
            ticker,
            start=self.config["start_date"],
            end=self.config["end_date"],
            auto_adjust=True,
            progress=False,
        )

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

        dataframe.index.name = "date"
        dataframe = dataframe.reset_index()

        dataframe["ticker"] = ticker
        dataframe["currency"] = self.config["currency"]
        dataframe["source"] = self.config["data"]["price_source"]
        dataframe["usage"] = self.config["data"]["price_source_usage"]

        dataframe.to_parquet(cache_path, index=False)

        provenance = create_provenance(
            dataset_name=f"{ticker}_prices",
            ticker=ticker,
            source="Yahoo Finance",
            source_url="https://finance.yahoo.com",
            usage=self.config["data"]["price_source_usage"],
            license_status="Research-only; verify terms before redistribution",
            file_path=cache_path,
            notes="Daily OHLCV price history",
        )

        save_provenance(
            provenance=provenance,
            snapshot_dir=self.snapshot_dir,
        )

        return dataframe


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------

REQUIRED_PRICE_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "ticker",
    "source",
    "usage",
]


def validate_price_data(
    dataframe: pd.DataFrame,
    max_stale_days: int,
    minimum_history_days: int,
) -> dict:
    issues = []

    if dataframe is None or dataframe.empty:
        issues.append("Price dataframe is empty")

        return {
            "passed": False,
            "issues": issues,
            "row_count": 0,
        }

    missing_columns = [
        column for column in REQUIRED_PRICE_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        issues.append(f"Missing required columns: {missing_columns}")

    for column in ["open", "high", "low", "close", "volume"]:
        if column in dataframe.columns and dataframe[column].isna().any():
            issues.append(f"Missing values found in {column}")

    if "close" in dataframe.columns and (dataframe["close"] <= 0).any():
        issues.append("Non-positive closing prices found")

    if "high" in dataframe.columns and "low" in dataframe.columns:
        invalid_high_low = dataframe["high"] < dataframe["low"]

        if invalid_high_low.any():
            issues.append("High price is lower than low price")

    if "date" in dataframe.columns:
        dates = pd.to_datetime(dataframe["date"])

        if dates.duplicated().any():
            issues.append("Duplicate dates found")

        if not dates.is_monotonic_increasing:
            issues.append("Dates are not sorted")

        last_date = dates.max()
        stale_days = (pd.Timestamp.today().normalize() - last_date).days

        if stale_days > max_stale_days:
            issues.append(
                f"Price data is stale by {stale_days} days"
            )

        if len(dataframe) < minimum_history_days:
            issues.append(
                f"Insufficient history: {len(dataframe)} rows; "
                f"minimum required is {minimum_history_days}"
            )

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "row_count": len(dataframe),
    }


# ---------------------------------------------------------------------------
# Corporate actions
# ---------------------------------------------------------------------------

class CorporateActionHandler:
    def __init__(self, config: dict):
        self.config = config
        self.processed_dir = ROOT / config["data"]["processed_dir"]
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.action_log_path = (
            self.processed_dir / "corporate_actions_log.parquet"
        )

    def validate_price_adjustment(
        self,
        price_data: pd.DataFrame,
        ticker: str,
    ) -> dict:
        issues = []

        if price_data.empty:
            issues.append("No price data available")

        if "close" not in price_data.columns:
            issues.append("Closing price column missing")

        if "adj_close" in price_data.columns:
            if (price_data["adj_close"] <= 0).any():
                issues.append("Non-positive adjusted closing prices")

        return {
            "ticker": ticker,
            "passed": len(issues) == 0,
            "issues": issues,
        }

    def create_placeholder_log(self) -> None:
        if self.action_log_path.exists():
            return

        placeholder = pd.DataFrame(
            columns=[
                "ticker",
                "action_type",
                "effective_date",
                "ratio",
                "amount",
                "source",
                "notes",
                "logged_at",
            ]
        )

        placeholder.to_parquet(self.action_log_path, index=False)


# ---------------------------------------------------------------------------
# Research knowledge memory
# ---------------------------------------------------------------------------

class ResearchKnowledgeMemory:
    def __init__(self, config: dict):
        self.config = config
        self.memory_path = ROOT / config["research"][
            "knowledge_memory_path"
        ]

        self.memory_path.parent.mkdir(parents=True, exist_ok=True)

    def append_event(
        self,
        event_type: str,
        ticker: str,
        summary: str,
        evidence: str,
        decision: str,
    ) -> None:
        record = pd.DataFrame(
            [
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event_type": event_type,
                    "ticker": ticker,
                    "summary": summary,
                    "evidence": evidence,
                    "decision": decision,
                }
            ]
        )

        if self.memory_path.exists():
            existing = pd.read_parquet(self.memory_path)
            updated = pd.concat([existing, record], ignore_index=True)
        else:
            updated = record

        updated.to_parquet(self.memory_path, index=False)

    def load_memory(self) -> pd.DataFrame:
        if not self.memory_path.exists():
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "event_type",
                    "ticker",
                    "summary",
                    "evidence",
                    "decision",
                ]
            )

        return pd.read_parquet(self.memory_path)


# ---------------------------------------------------------------------------
# Filings ingestion
# ---------------------------------------------------------------------------

class FilingsIngestor:
    def __init__(self, config: dict):
        self.config = config
        self.raw_filings_dir = (
            ROOT / config["data"]["raw_dir"] / "filings"
        )

        self.raw_filings_dir.mkdir(parents=True, exist_ok=True)

    def get_sec_user_agent(self) -> str:
        user_agent = os.getenv(
            self.config["filings"]["user_agent_env_var"],
            "",
        )

        if not user_agent:
            raise ValueError(
                "SEC_USER_AGENT environment variable is required "
                "for SEC EDGAR access"
            )

        return user_agent

    def check_sec_access(self) -> dict:
        if not self.config["filings"]["sec_edgar_enabled"]:
            return {
                "enabled": False,
                "status": "Disabled by configuration",
            }

        try:
            self.get_sec_user_agent()

            return {
                "enabled": True,
                "status": "User agent configured",
            }

        except ValueError as error:
            return {
                "enabled": True,
                "status": str(error),
            }

    def check_uk_filings_access(self) -> dict:
        if not self.config["filings"]["uk_filings_enabled"]:
            return {
                "enabled": False,
                "status": "Disabled by configuration",
            }

        return {
            "enabled": True,
            "status": (
                "UK filing ingestion requires an approved, licensed "
                "data provider. Do not scrape restricted data."
            ),
        }


# ---------------------------------------------------------------------------
# Main Stage 1 workflow
# ---------------------------------------------------------------------------

def main():
    config = load_config()
    logger = configure_logging()

    logger.info("Starting Stage 1: Foundation")
    logger.info(f"Market: {config['market']}")
    logger.info(f"Price source: {config['data']['price_source']}")
    logger.info(f"Usage: {config['data']['price_source_usage']}")

    # Create required folders
    for folder in [
        config["data"]["cache_dir"],
        config["data"]["raw_dir"],
        config["data"]["processed_dir"],
        config["data"]["snapshot_dir"],
    ]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    loader = PriceLoader(config)
    corporate_actions = CorporateActionHandler(config)
    knowledge_memory = ResearchKnowledgeMemory(config)
    filings = FilingsIngestor(config)

    corporate_actions.create_placeholder_log()

    quality_results = []

    for ticker in config["tickers"]:
        logger.info(f"Processing {ticker}")

        try:
            price_data = loader.load_prices(ticker)

            quality = validate_price_data(
                dataframe=price_data,
                max_stale_days=config["data"]["max_stale_days"],
                minimum_history_days=config["data"][
                    "minimum_history_days"
                ],
            )

            adjustment_check = corporate_actions.validate_price_adjustment(
                price_data=price_data,
                ticker=ticker,
            )

            quality_results.append(
                {
                    "ticker": ticker,
                    "price_quality_passed": quality["passed"],
                    "price_quality_issues": "; ".join(quality["issues"]),
                    "row_count": quality["row_count"],
                    "corporate_action_passed": adjustment_check["passed"],
                    "corporate_action_issues": "; ".join(
                        adjustment_check["issues"]
                    ),
                }
            )

            knowledge_memory.append_event(
                event_type="data_load",
                ticker=ticker,
                summary="Price data loaded and validated",
                evidence=f"{len(price_data)} rows loaded",
                decision=(
                    "Data available for research"
                    if quality["passed"]
                    else "Data quality issues found"
                ),
            )

            if quality["passed"]:
                logger.info(f"{ticker}: data quality passed")
            else:
                logger.warning(
                    f"{ticker}: data quality issues: {quality['issues']}"
                )

        except Exception as error:
            logger.error(f"Failed to process {ticker}: {error}")

            quality_results.append(
                {
                    "ticker": ticker,
                    "price_quality_passed": False,
                    "price_quality_issues": str(error),
                    "row_count": 0,
                    "corporate_action_passed": False,
                    "corporate_action_issues": "Price data unavailable",
                }
            )

    quality_report = pd.DataFrame(quality_results)

    processed_dir = ROOT / config["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    quality_report_path = processed_dir / "stage_1_quality_report.csv"
    quality_report.to_csv(quality_report_path, index=False)

    sec_status = filings.check_sec_access()
    uk_status = filings.check_uk_filings_access()

    logger.info(f"SEC filings status: {sec_status}")
    logger.info(f"UK filings status: {uk_status}")

    logger.info(f"Quality report saved to {quality_report_path}")
    logger.info("Stage 1 complete")

    print("
Stage 1 complete.")
    print(f"Quality report: {quality_report_path}")
    print(f"Research memory: {knowledge_memory.memory_path}")


if __name__ == "__main__":
    main()
