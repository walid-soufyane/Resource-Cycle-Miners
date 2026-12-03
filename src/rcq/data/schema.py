"""Dataset schemas.

All datasets are long-format CSV files (optionally gzip-compressed). Monetary
values are in a single base currency (USD by default) and the caller is
responsible for currency conversion. The schema is deliberately vendor-neutral
so that licensed data (e.g. from an academic subscription) can be exported into
it without redistributing that data with this repository.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    filename: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    date_columns: tuple[str, ...] = ()
    key: tuple[str, ...] = ()
    required_dataset: bool = True
    description: str = ""


SPECS: dict[str, DatasetSpec] = {
    "securities": DatasetSpec(
        name="securities",
        filename="securities.csv",
        required=("ticker", "name", "primary_commodity", "country", "listing_date"),
        optional=("delisting_date", "delisting_reason", "delisting_return", "exchange"),
        date_columns=("listing_date", "delisting_date"),
        key=("ticker",),
        description=(
            "Security master including DELISTED securities (needed to avoid survivorship bias). "
            "delisting_reason is one of merger | performance | other."
        ),
    ),
    "prices": DatasetSpec(
        name="prices",
        filename="prices.csv",
        required=("date", "ticker", "close", "adj_close", "volume", "market_cap"),
        date_columns=("date",),
        key=("date", "ticker"),
        description=(
            "Daily prices in base currency. adj_close is adjusted for splits and dividends "
            "(total-return index); close is the raw traded price; volume is in shares."
        ),
    ),
    "fundamentals": DatasetSpec(
        name="fundamentals",
        filename="fundamentals.csv",
        required=(
            "ticker",
            "period_end",
            "frequency",
            "revenue_ttm",
            "ebitda_ttm",
            "total_assets",
            "total_debt",
            "cash",
            "book_equity",
            "shares_outstanding",
        ),
        optional=("report_date", "aisc_margin", "reserve_life_years"),
        date_columns=("period_end", "report_date"),
        key=("ticker", "period_end"),
        description=(
            "As-first-reported fundamentals. Flows are trailing-twelve-month values at period_end. "
            "report_date is the public filing date; if missing, a conservative lag is applied. "
            "shares_outstanding must be split-adjusted."
        ),
    ),
    "commodities": DatasetSpec(
        name="commodities",
        filename="commodities.csv",
        required=("date", "commodity", "price"),
        optional=("next_price", "tenor_gap_years", "inventory"),
        date_columns=("date",),
        key=("date", "commodity"),
        description=(
            "Commodity prices. price is the spot or front-contract settlement (or a rolled excess-return "
            "index for momentum); next_price is the next contract, tenor_gap_years the time between the two "
            "maturities. inventory (optional) is an exchange-reported stock level."
        ),
    ),
    "rates": DatasetSpec(
        name="rates",
        filename="rates.csv",
        required=("date", "rf_annual"),
        date_columns=("date",),
        key=("date",),
        description="Risk-free rate as an annualised decimal (0.05 = 5%).",
    ),
    "revenue_mix": DatasetSpec(
        name="revenue_mix",
        filename="revenue_mix.csv",
        required=("ticker", "period_end", "commodity", "share"),
        optional=("report_date",),
        date_columns=("period_end", "report_date"),
        key=("ticker", "period_end", "commodity"),
        required_dataset=False,
        description="Revenue share by commodity from segment disclosures; falls back to primary_commodity.",
    ),
    "company_countries": DatasetSpec(
        name="company_countries",
        filename="company_countries.csv",
        required=("ticker", "period_end", "country", "share"),
        optional=("report_date",),
        date_columns=("period_end", "report_date"),
        key=("ticker", "period_end", "country"),
        required_dataset=False,
        description="Share of production (or asset value) by country; falls back to the master's country.",
    ),
    "country_risk": DatasetSpec(
        name="country_risk",
        filename="country_risk.csv",
        required=("country", "year", "risk_score"),
        optional=("available_date",),
        date_columns=("available_date",),
        key=("country", "year"),
        required_dataset=False,
        description=(
            "Jurisdiction risk score, higher = riskier (e.g. minus the mean of selected WGI estimates). "
            "Use archived vintages where possible: current WGI releases revise history."
        ),
    ),
    "benchmark": DatasetSpec(
        name="benchmark",
        filename="benchmark.csv",
        required=("date", "benchmark_tri"),
        optional=("name",),
        date_columns=("date",),
        key=("date",),
        required_dataset=False,
        description="Optional external benchmark total-return index (e.g. an ETF you are licensed to use).",
    ),
}
