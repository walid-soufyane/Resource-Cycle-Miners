import numpy as np
import pandas as pd
import pytest

from rcq.features.fundamentals import operating_leverage, prepare_fundamentals

T = pd.Timestamp


def _rows():
    base = {
        "ticker": "A",
        "frequency": "Q",
        "revenue_ttm": 100.0,
        "ebitda_ttm": 30.0,
        "total_debt": 50.0,
        "cash": 10.0,
        "book_equity": 80.0,
        "aisc_margin": np.nan,
        "reserve_life_years": 10.0,
    }
    return pd.DataFrame(
        [
            {
                **base,
                "period_end": T("2019-03-31"),
                "report_date": T("2019-05-01"),
                "total_assets": 200.0,
                "shares_outstanding": 100.0,
            },
            {
                **base,
                "period_end": T("2019-12-31"),
                "report_date": T("2020-02-15"),
                "total_assets": 210.0,
                "shares_outstanding": 104.0,
            },
            {
                **base,
                "period_end": T("2020-03-31"),
                "report_date": T("2020-04-20"),
                "total_assets": 230.0,
                "shares_outstanding": 110.0,
                "ebitda_ttm": -5.0,
                "aisc_margin": 0.4,
            },
        ]
    )


def test_derived_ratios(cfg):
    f = prepare_fundamentals(_rows(), cfg)
    first = f.iloc[0]
    assert first["ebitda_margin"] == pytest.approx(0.30)
    assert first["cost_margin"] == pytest.approx(0.30)  # falls back to EBITDA margin
    assert first["net_debt_to_ebitda"] == pytest.approx(40.0 / 30.0)
    last = f.iloc[2]
    assert np.isnan(last["net_debt_to_ebitda"])  # undefined for negative EBITDA
    assert last["cost_margin"] == pytest.approx(0.4)  # reported AISC margin preferred


def test_year_on_year_changes_use_prior_year_report(cfg):
    f = prepare_fundamentals(_rows(), cfg)
    assert np.isnan(f.iloc[0]["asset_growth"])
    assert np.isnan(f.iloc[1]["asset_growth"])  # no report ~365 days earlier (+/-45d)
    assert f.iloc[2]["asset_growth"] == pytest.approx(230.0 / 200.0 - 1.0)
    assert f.iloc[2]["net_issuance"] == pytest.approx(np.log(110.0 / 100.0))


def test_derived_row_available_only_when_both_reports_are_public(cfg):
    rows = _rows()
    rows.loc[0, "report_date"] = T("2020-06-01")  # prior-year report published late
    f = prepare_fundamentals(rows, cfg)
    assert f.iloc[2]["available_date"] == T("2020-06-01")


def test_missing_report_date_gets_configured_lag(cfg):
    rows = _rows()
    rows.loc[1, "report_date"] = pd.NaT
    f = prepare_fundamentals(rows, cfg)
    assert f.iloc[1]["available_date"] == T("2019-12-31") + pd.Timedelta(days=cfg["lags"]["quarterly_report_days"])


def test_operating_leverage_floor_and_cap():
    m = pd.Series([0.5, 0.1, 0.01, -0.2, np.nan])
    ol = operating_leverage(m, floor=0.05, cap=15.0)
    assert ol.iloc[0] == pytest.approx(2.0)
    assert ol.iloc[1] == pytest.approx(10.0)
    assert ol.iloc[2] == pytest.approx(15.0)  # 1/0.05 = 20 capped at 15
    assert ol.iloc[3] == pytest.approx(15.0)
    assert np.isnan(ol.iloc[4])
