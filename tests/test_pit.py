import pandas as pd

from rcq.pit import add_available_date, country_risk_available, latest_available, latest_period_rows

T = pd.Timestamp


def _fund():
    return pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "B"],
            "period_end": [T("2020-03-31"), T("2020-06-30"), T("2020-09-30"), T("2020-06-30")],
            "report_date": [T("2020-05-10"), pd.NaT, T("2020-11-20"), T("2020-08-01")],
            "x": [1.0, 2.0, 3.0, 9.0],
        }
    )


def test_available_date_uses_report_date_else_lag():
    f = add_available_date(_fund(), 60)
    assert f.loc[0, "available_date"] == T("2020-05-10")
    assert f.loc[1, "available_date"] == T("2020-06-30") + pd.Timedelta(days=60)


def test_latest_available_ignores_unpublished_rows():
    f = add_available_date(_fund(), 60)
    snap = latest_available(f, T("2020-08-15"))
    assert snap.loc["A", "x"] == 1.0  # Q2 row only available 2020-08-29
    assert snap.loc["B", "x"] == 9.0
    snap = latest_available(f, T("2020-09-01"))
    assert snap.loc["A", "x"] == 2.0
    assert latest_available(f, T("2020-01-01")).empty


def test_latest_period_rows_returns_whole_split():
    mix = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "A"],
            "period_end": [T("2019-12-31"), T("2019-12-31"), T("2020-12-31"), T("2020-12-31")],
            "commodity": ["gold", "copper", "gold", "copper"],
            "share": [0.5, 0.5, 0.8, 0.2],
            "available_date": [T("2020-03-31"), T("2020-03-31"), T("2021-03-31"), T("2021-03-31")],
        }
    )
    rows = latest_period_rows(mix, T("2021-01-15"))
    assert set(rows["share"]) == {0.5}
    rows = latest_period_rows(mix, T("2021-04-01"))
    assert sorted(rows["share"]) == [0.2, 0.8]


def test_country_risk_default_publication_lag():
    cr = pd.DataFrame({"country": ["X"], "year": [2019], "risk_score": [0.3], "available_date": [pd.NaT]})
    out = country_risk_available(cr, 365)
    assert out.loc[0, "available_date"] == T("2019-12-31") + pd.Timedelta(days=365)
