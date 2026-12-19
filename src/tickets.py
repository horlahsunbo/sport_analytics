"""Build N accumulator tickets with NO shared games, following reports/leg_filters.md:
  - only matches with bookmaker odds; skip legs where the model is > MAX_GAP above the market
    (the model is overconfident exactly when it disagrees with the market)
  - rank legs by the average of model and market probability
  - each ticket = the highest-probability combination of `legs` picks whose total odds reach `target`
  - later tickets cannot reuse games from earlier ones (one bad result cannot sink every ticket)
  - each leg gets a drift threshold: if your bookmaker's over price is more than DRIFT above the price we
    saw, drop the leg (over 2.5 legs that drifted > 10% landed 49% vs 69% expected, 2019-2025)

  python3 src/tickets.py predictions/2026-12-05_2026-12-07_over25_frozen2026-12-05.csv --from 2026-12-05
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from acca import best_slip  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_GAP, DRIFT = 0.05, 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--tickets", type=int, default=2); ap.add_argument("--legs", type=int, default=7)
    ap.add_argument("--target", type=float, default=10.0); ap.add_argument("--pool", type=int, default=24)
    ap.add_argument("--after", help="only games kicking off after this UK time, e.g. '2026-12-19 12:00'")
    a = ap.parse_args()
    p = pd.read_csv(ROOT / a.pred, parse_dates=["date"])
    pool = p[(p.date >= pd.Timestamp(a.start)) & p.p_market.notna() & p.odds_over.notna()].copy()
    if a.after:  # fixture times are UK time
        ko = pool.date + pd.to_timedelta(pool.time.fillna("23:59").astype(str) + ":00")
        pool = pool[ko > pd.Timestamp(a.after)]
    pool["gap"] = pool.p_model - pool.p_market
    skipped = pool[pool.gap > MAX_GAP]
    pool = pool[pool.gap <= MAX_GAP]
    pool["p_blend"] = (pool.p_model + pool.p_market) / 2
    md = [f"# Tickets from {a.start}: {a.tickets} x {a.legs} over 2.5 legs, target odds {a.target:g}\n",
          f"Pool: {len(pool)} matches with bookmaker odds; {len(skipped)} skipped because the model was more than "
          f"{MAX_GAP:.0%} above the market. Odds are average bookmaker odds when the fixtures file was downloaded; "
          f"**drop a leg if your bookmaker's over 2.5 price is above `drop if above`** (a > {DRIFT:.0%} drift).\n"]
    used = set()
    for t in range(1, a.tickets + 1):
        cand = pool[~pool.index.isin(used)]
        legs = a.legs
        s, odds, pb = best_slip(cand, "odds_over", a.target, legs, pool=a.pool, prob_col="p_blend")
        while s is None and legs < 10:
            legs += 1
            s, odds, pb = best_slip(cand, "odds_over", a.target, legs, pool=a.pool, prob_col="p_blend")
        if s is None:
            md.append(f"\n## Ticket {t}: could not reach odds {a.target:g} with up to 10 legs\n"); break
        idx = cand.reset_index().set_index(["league", "date", "home", "away"]).loc[
            list(zip(s.league, s.date, s.home, s.away)), "index"]
        used |= set(idx)
        s = s.sort_values(["date", "time"])
        show = s.assign(day=s.date.dt.strftime("%a %d %b"), match=s.home + " v " + s.away,
                        model=(s.p_model * 100).round(1), market=(s.p_market * 100).round(1),
                        odds=s.odds_over.round(2), drop_if_above=(s.odds_over * (1 + DRIFT)).round(2))
        md += [f"\n## Ticket {t}: {legs} legs, total odds {odds:.2f}\n",
               f"Chance all legs land: **{s.p_model.prod():.1%}** (model), **{s.p_market.prod():.1%}** (market).\n",
               show[["day", "time", "league", "match", "model", "market", "odds", "drop_if_above"]]
               .rename(columns={"drop_if_above": "drop if above"}).to_markdown(index=False), "\n"]
    if len(skipped):
        sk = skipped.sort_values("gap", ascending=False).head(8)
        md += ["\n## Skipped: model much more optimistic than the market\n",
               sk.assign(match=sk.home + " v " + sk.away, model=(sk.p_model * 100).round(1),
                         market=(sk.p_market * 100).round(1))[["league", "match", "model", "market"]]
               .to_markdown(index=False), "\n"]
    out = ROOT / f"reports/tickets_{a.start}.md"
    out.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
