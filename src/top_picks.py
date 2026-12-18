"""Top-N over 2.5 picks for a weekend, with the filters learned so far (reports/leg_filters.md,
reports/backtest_*): only matches with bookmaker odds; skip matches where the model is > MAX_GAP above
the market; rank by the average of model and market probability; give each pick a 'drop if above'
price (+10% drift). Also shows how many of the top N landed per weekend in 2015-2025 (same filters,
out-of-sample walk-forward predictions), so you know what range to expect.

  python3 src/top_picks.py predictions/<file>_over25_frozen<date>.csv --from 2026-12-18 --n 30
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_GAP, DRIFT = 0.05, 0.10


def select(df, n):
    d = df[df.p_market.notna()].copy()
    d = d[(d.p_model - d.p_market) <= MAX_GAP]
    d["p_blend"] = (d.p_model + d.p_market) / 2
    return d.nlargest(n, "p_blend")


def history(n):
    w = pd.read_parquet(ROOT / "data/processed/ou25_walkforward.parquet")
    dt = pd.to_datetime(w.date)
    w = w[dt.dt.dayofweek.isin([4, 5, 6, 0])].copy()
    w["weekend"] = (dt - pd.to_timedelta((dt.dt.dayofweek - 4) % 7, unit="D")).dt.normalize()
    hits = [select(g, n).target.sum() for _, g in w.groupby("weekend") if g.p_market.notna().sum() >= n * 2]
    return np.array(hits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--after", help="only games kicking off after this UK time, e.g. '2026-12-18 18:00'")
    a = ap.parse_args()
    p = pd.read_csv(ROOT / a.pred, parse_dates=["date"])
    p = p[p.date >= pd.Timestamp(a.start)]
    if a.end:
        p = p[p.date <= pd.Timestamp(a.end)]
    if a.after:  # fixture times are UK time; games without a time are kept
        ko = p.date + pd.to_timedelta(p.time.fillna("23:59").astype(str) + ":00")
        p = p[ko > pd.Timestamp(a.after)]
    s = select(p, a.n).sort_values(["date", "time"])
    h = history(a.n)
    md = [f"# Top {a.n} over 2.5 picks from {a.start}\n",
          f"Expected to land (model): **{s.p_model.sum():.1f} of {len(s)}**; market says {s.p_market.sum():.1f}.\n",
          f"History (2015-2025, {len(h)} weekends, same filters): median {np.median(h):.0f} of {a.n} landed; "
          f"half of weekends between {np.percentile(h, 25):.0f} and {np.percentile(h, 75):.0f}; "
          f"worst {h.min():.0f}, best {h.max():.0f}. All {a.n} landed in {int((h == a.n).sum())} weekends.\n",
          "Drop a pick if your bookmaker's over 2.5 price is above `drop if above` (late drift = bad sign).\n",
          s.assign(day=s.date.dt.strftime("%a %d"), match=s.home + " v " + s.away,
                   model=(s.p_model * 100).round(1), market=(s.p_market * 100).round(1),
                   odds=s.odds_over.round(2), drop_if_above=(s.odds_over * (1 + DRIFT)).round(2))
          [["day", "time", "league", "match", "model", "market", "odds", "drop_if_above"]]
          .rename(columns={"drop_if_above": "drop if above"}).to_markdown(index=False)]
    out = ROOT / f"reports/top{a.n}_over25_{a.start}.md"
    out.write_text("\n".join(md)); print("\n".join(md[:4]))
    return s


if __name__ == "__main__":
    main()
