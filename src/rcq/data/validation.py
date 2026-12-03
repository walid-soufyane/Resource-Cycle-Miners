"""Data validation.

Each check returns issues with a level:

* ERROR - the data violate the schema or a point-in-time rule; the backtest must not run.
* WARN  - plausible data problem (stale prices, suspicious jumps, possible survivorship bias).
* INFO  - an assumption will be applied (e.g. a default reporting lag for missing report dates).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .loaders import DataBundle

LEVELS = ("ERROR", "WARN", "INFO")


@dataclass
class Issue:
    level: str
    dataset: str
    check: str
    message: str
    count: int = 0


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    def add(self, level: str, dataset: str, check: str, message: str, count: int = 0) -> None:
        assert level in LEVELS
        self.issues.append(Issue(level, dataset, check, message, int(count)))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "ERROR"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "WARN"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def checks(self, level: str | None = None) -> set[str]:
        return {i.check for i in self.issues if level is None or i.level == level}

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [i.__dict__ for i in self.issues], columns=["level", "dataset", "check", "message", "count"]
        )

    def summary(self) -> str:
        if not self.issues:
            return "Validation: no issues found."
        lines = [f"Validation: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        for i in self.issues:
            lines.append(f"  [{i.level}] {i.dataset}.{i.check}: {i.message}")
        return "\n".join(lines)

    def raise_if_errors(self) -> None:
        if self.errors:
            raise ValueError(self.summary())


def _duplicates(df: pd.DataFrame, key: list[str]) -> int:
    return int(df.duplicated(subset=key).sum())


def check_securities(sec: pd.DataFrame, rep: ValidationReport) -> None:
    n = _duplicates(sec, ["ticker"])
    if n:
        rep.add("ERROR", "securities", "duplicate_ticker", "duplicate tickers in security master", n)
    bad = sec["delisting_date"].notna() & (sec["delisting_date"] < sec["listing_date"])
    if bad.any():
        rep.add("ERROR", "securities", "delisting_before_listing", "delisting_date precedes listing_date", bad.sum())
    no_reason = sec["delisting_date"].notna() & sec["delisting_reason"].isna()
    if no_reason.any():
        rep.add(
            "WARN",
            "securities",
            "missing_delisting_reason",
            "delisted securities without a reason; the 'other' default delisting return will be used",
            no_reason.sum(),
        )
    bad_reason = sec["delisting_reason"].notna() & ~sec["delisting_reason"].isin(["merger", "performance", "other"])
    if bad_reason.any():
        rep.add(
            "ERROR",
            "securities",
            "unknown_delisting_reason",
            "reason must be merger|performance|other",
            bad_reason.sum(),
        )
    if sec["delisting_date"].notna().sum() == 0:
        rep.add(
            "WARN",
            "securities",
            "no_delistings",
            "no delisted securities: results may suffer from survivorship bias unless none truly delisted",
        )


def check_prices(prices: pd.DataFrame, sec: pd.DataFrame, rep: ValidationReport, stale_run: int = 5) -> None:
    n = _duplicates(prices, ["date", "ticker"])
    if n:
        rep.add("ERROR", "prices", "duplicate_rows", "duplicate (date, ticker) rows", n)
    for col in ("close", "adj_close", "market_cap"):
        bad = (prices[col] <= 0).sum()
        if bad:
            rep.add("ERROR", "prices", f"non_positive_{col}", f"{col} must be > 0", bad)
    if (prices["volume"] < 0).sum():
        rep.add("ERROR", "prices", "negative_volume", "volume must be >= 0", (prices["volume"] < 0).sum())
    nan_adj = prices["adj_close"].isna().sum()
    if nan_adj:
        rep.add("WARN", "prices", "missing_adj_close", "rows with missing adj_close are ignored", nan_adj)

    unknown = ~prices["ticker"].isin(sec["ticker"])
    if unknown.any():
        rep.add(
            "ERROR",
            "prices",
            "unknown_ticker",
            "tickers missing from the security master",
            prices.loc[unknown, "ticker"].nunique(),
        )

    merged = prices[["date", "ticker"]].merge(
        sec[["ticker", "listing_date", "delisting_date"]], on="ticker", how="left"
    )
    after = merged["delisting_date"].notna() & (merged["date"] > merged["delisting_date"])
    if after.any():
        rep.add("ERROR", "prices", "price_after_delisting", "prices dated after the delisting date", after.sum())
    before = merged["date"] < merged["listing_date"]
    if before.any():
        rep.add("WARN", "prices", "price_before_listing", "prices dated before the listing date", before.sum())

    p = prices.sort_values(["ticker", "date"])
    prev = p.groupby("ticker")["adj_close"].shift(1)
    ret = p["adj_close"] / prev - 1.0
    jumps = (ret.abs() > 0.75).sum()
    if jumps:
        rep.add(
            "WARN",
            "prices",
            "extreme_return",
            "daily |return| > 75%: check for unadjusted splits or bad ticks",
            jumps,
        )
    same = (ret == 0).astype(int)
    # length of each run of unchanged prices, per ticker
    run_id = (same.diff().fillna(1) != 0).cumsum()
    run_len = same.groupby([p["ticker"], run_id]).transform("sum")
    stale_tickers = p.loc[(same == 1) & (run_len >= stale_run), "ticker"].nunique()
    if stale_tickers:
        rep.add(
            "WARN",
            "prices",
            "stale_prices",
            f"tickers with >= {stale_run} consecutive unchanged prices (stale or illiquid)",
            stale_tickers,
        )
    last = p.groupby("ticker")["date"].max()
    end = p["date"].max()
    sec_idx = sec.set_index("ticker")
    ended = last[(last < end - pd.Timedelta(days=10))]
    undocumented = [t for t in ended.index if t in sec_idx.index and pd.isna(sec_idx.loc[t, "delisting_date"])]
    if undocumented:
        rep.add(
            "WARN",
            "prices",
            "series_end_without_delisting",
            "price history ends early without a delisting record; treated as an 'other' delisting",
            len(undocumented),
        )


def check_fundamentals(f: pd.DataFrame, rep: ValidationReport) -> None:
    n = _duplicates(f, ["ticker", "period_end"])
    if n:
        rep.add("ERROR", "fundamentals", "duplicate_rows", "duplicate (ticker, period_end) rows", n)
    bad = f["report_date"].notna() & (f["report_date"] < f["period_end"])
    if bad.any():
        rep.add("ERROR", "fundamentals", "report_before_period_end", "report_date precedes period_end", bad.sum())
    if (~f["frequency"].isin(["A", "Q"])).any():
        rep.add(
            "ERROR",
            "fundamentals",
            "bad_frequency",
            "frequency must be 'A' or 'Q'",
            (~f["frequency"].isin(["A", "Q"])).sum(),
        )
    for col in ("total_assets", "shares_outstanding"):
        bad_n = (f[col] <= 0).sum()
        if bad_n:
            rep.add("ERROR", "fundamentals", f"non_positive_{col}", f"{col} must be > 0", bad_n)
    if (f["revenue_ttm"] < 0).any():
        rep.add("ERROR", "fundamentals", "negative_revenue", "revenue_ttm must be >= 0", (f["revenue_ttm"] < 0).sum())
    if (f["book_equity"] <= 0).any():
        rep.add(
            "WARN",
            "fundamentals",
            "non_positive_book_equity",
            "book-to-market is undefined for these rows",
            (f["book_equity"] <= 0).sum(),
        )
    missing_rd = f["report_date"].isna().sum()
    if missing_rd:
        rep.add(
            "INFO",
            "fundamentals",
            "default_report_lag",
            "rows without report_date get the configured default lag",
            missing_rd,
        )


def check_commodities(c: pd.DataFrame, rep: ValidationReport) -> None:
    n = _duplicates(c, ["date", "commodity"])
    if n:
        rep.add("ERROR", "commodities", "duplicate_rows", "duplicate (date, commodity) rows", n)
    if (c["price"] <= 0).any():
        rep.add("ERROR", "commodities", "non_positive_price", "price must be > 0", (c["price"] <= 0).sum())
    if (c["next_price"] <= 0).any():
        rep.add(
            "ERROR", "commodities", "non_positive_next_price", "next_price must be > 0", (c["next_price"] <= 0).sum()
        )
    gap_bad = c["next_price"].notna() & ~(c["tenor_gap_years"] > 0)
    if gap_bad.any():
        rep.add(
            "ERROR", "commodities", "missing_tenor_gap", "next_price needs a positive tenor_gap_years", gap_bad.sum()
        )


def check_shares(df: pd.DataFrame, name: str, group_col: str, rep: ValidationReport) -> None:
    if (df["share"] < 0).any():
        rep.add("ERROR", name, "negative_share", "shares must be >= 0", (df["share"] < 0).sum())
    total = df.groupby(["ticker", "period_end"])["share"].sum()
    off = ((total - 1.0).abs() > 0.02).sum()
    if off:
        rep.add(
            "WARN",
            name,
            "shares_do_not_sum_to_one",
            f"{group_col} shares not summing to 1 (they are renormalised)",
            off,
        )
    bad = df["report_date"].notna() & (df["report_date"] < df["period_end"])
    if bad.any():
        rep.add("ERROR", name, "report_before_period_end", "report_date precedes period_end", bad.sum())


def check_rates(r: pd.DataFrame, rep: ValidationReport) -> None:
    if _duplicates(r, ["date"]):
        rep.add("ERROR", "rates", "duplicate_rows", "duplicate dates", _duplicates(r, ["date"]))
    if (r["rf_annual"].abs() > 0.3).any():
        rep.add(
            "WARN",
            "rates",
            "rate_units",
            "rf_annual above 30%: is it in percent instead of decimal?",
            (r["rf_annual"].abs() > 0.3).sum(),
        )


def validate_bundle(bundle: DataBundle, cfg: dict | None = None) -> ValidationReport:
    rep = ValidationReport()
    check_securities(bundle.securities, rep)
    check_prices(bundle.prices, bundle.securities, rep)
    check_fundamentals(bundle.fundamentals, rep)
    check_commodities(bundle.commodities, rep)
    check_rates(bundle.rates, rep)
    if bundle.revenue_mix is not None:
        check_shares(bundle.revenue_mix, "revenue_mix", "commodity", rep)
        if cfg is not None:
            unknown = ~bundle.revenue_mix["commodity"].isin(cfg["universe"]["commodities"])
            if unknown.any():
                rep.add(
                    "INFO",
                    "revenue_mix",
                    "uncovered_commodity",
                    "revenue from commodities outside the signal set",
                    unknown.sum(),
                )
    if bundle.company_countries is not None:
        check_shares(bundle.company_countries, "company_countries", "country", rep)
    if bundle.country_risk is not None and _duplicates(bundle.country_risk, ["country", "year"]):
        rep.add(
            "ERROR",
            "country_risk",
            "duplicate_rows",
            "duplicate (country, year)",
            _duplicates(bundle.country_risk, ["country", "year"]),
        )
    if bundle.data_status == "UNKNOWN":
        rep.add(
            "INFO",
            "manifest",
            "data_status_unknown",
            "no MANIFEST.json data_status; the config's meta.data_status is used",
        )
    if cfg is not None:
        covered = set(cfg["universe"]["commodities"])
        present = set(bundle.commodities["commodity"].unique())
        missing = covered - present
        if missing:
            rep.add(
                "WARN",
                "commodities",
                "missing_commodity_series",
                f"no price series for {sorted(missing)}",
                len(missing),
            )
    return rep
