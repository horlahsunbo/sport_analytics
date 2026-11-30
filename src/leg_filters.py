"""Which 'confident' over legs fail more often than predicted? Tested on walk-forward (out-of-sample)
predictions 2015-2025, so any filter found here can be checked honestly.

Main question: line movement. If the over price DRIFTS (gets longer) between the early market price and
kick-off, does the leg land less often than the model said? A bettor can see this by re-checking odds
shortly before kick-off. Closing over/under odds exist from 2019-20.
Writes reports/leg_filters.md
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def ci(x, n=400):
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def table(d, by, line_name):
    rows = []
    for k, g in d.groupby(by, observed=True):
        lo, hi = ci((g.target - g.p_model).to_numpy())
        rows.append({by: k, "legs": len(g), "model expected": g.p_model.mean(), "actual": g.target.mean(),
                     "actual - expected": g.target.mean() - g.p_model.mean(), "95% CI": f"{lo:+.3f} to {hi:+.3f}"})
    return f"### {line_name}\n\n" + pd.DataFrame(rows).round(3).to_markdown(index=False) + "\n"


def prep(line, conf):
    w = pd.read_parquet(ROOT / f"data/processed/ou{str(line).replace('.', '')}_walkforward.parquet")
    m = pd.read_parquet(ROOT / "data/processed/matches.parquet",
                        columns=["league", "date", "home", "away", "odds_o25", "ou_avg_o", "ou_avg_close_o",
                                 "odds_h", "odds_d", "odds_a"])
    w = w.merge(m, on=["league", "date", "home", "away"], how="left")
    pre = w.odds_o25.fillna(w.ou_avg_o)
    w["drift"] = w.ou_avg_close_o / pre - 1  # over-2.5 price: >0 = drifted out (market less keen on goals)
    inv = 1 / w[["odds_h", "odds_d", "odds_a"]]
    p = inv.div(inv.sum(axis=1), axis=0)
    w["fav"] = np.select([p.odds_h >= 0.65, p.odds_a >= 0.6], ["strong home favourite", "strong away favourite"],
                         "no strong favourite")
    return w[w.p_model >= conf].copy()


def main():
    md = ["# Which confident over legs fail?\n",
          "Out-of-sample walk-forward predictions. `actual - expected` < 0 with a CI entirely below 0 means those "
          "legs land less often than the model says: a real reason to drop them.\n"]
    for line, conf in ((2.5, 0.65), (1.5, 0.85)):
        d = prep(line, conf)
        dd = d.dropna(subset=["drift"])
        dd["over 2.5 price move (early -> kick-off)"] = pd.cut(
            dd.drift, [-1, -0.05, -0.02, 0.02, 0.05, 0.10, 5],
            labels=["shortened > 5%", "shortened 2-5%", "steady (+-2%)", "drifted 2-5%", "drifted 5-10%", "drifted > 10%"])
        md.append(f"\n## Over {line} legs the model rated >= {conf:.0%}\n")
        md.append(table(dd, "over 2.5 price move (early -> kick-off)", f"By line movement (2019-2025, {len(dd):,} legs)"))
        md.append(table(d, "fav", f"By favourite type (2015-2025, {len(d):,} legs)"))
    out = ROOT / "reports/leg_filters.md"
    out.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()


def ticket_replay(legs=7, max_drift=0.05):
    """Weekend tickets 2019-2025: baseline (top picks, early odds) vs re-checked at kick-off (drop legs whose
    over price drifted more than max_drift, then take the top picks; paid at kick-off odds)."""
    w = pd.read_parquet(ROOT / "data/processed/ou25_walkforward.parquet")
    m = pd.read_parquet(ROOT / "data/processed/matches.parquet",
                        columns=["league", "date", "home", "away", "odds_o25", "ou_avg_o", "ou_avg_close_o"])
    w = w.merge(m, on=["league", "date", "home", "away"], how="left").dropna(subset=["ou_avg_close_o", "p_model"])
    w["pre"] = w.odds_o25.fillna(w.ou_avg_o)
    w["drift"] = w.ou_avg_close_o / w.pre - 1
    dt = pd.to_datetime(w.date)
    w = w[dt.dt.dayofweek.isin([4, 5, 6, 0])]
    w["weekend"] = (dt - pd.to_timedelta((dt.dt.dayofweek - 4) % 7, unit="D")).dt.normalize()
    rows = []
    for name, filt, odds in (("top picks, no re-check (early odds)", None, "pre"),
                             (f"top picks, drop legs drifted > {max_drift:.0%} (kick-off odds)", max_drift, "ou_avg_close_o")):
        res = []
        for _, g in w.groupby("weekend"):
            g = g if filt is None else g[g.drift <= filt]
            if len(g) < legs:
                continue
            s = g.nlargest(legs, "p_model")
            won = bool((s.target == 1).all())
            res.append({"odds": s[odds].prod(), "won": won, "legs_hit": s.target.sum(), "p": s.p_model.prod()})
        r = pd.DataFrame(res)
        profit = np.where(r.won, r.odds - 1, -1.0)
        rows.append({"ticket": f"{legs} x over 2.5: {name}", "weekends": len(r), "median odds": round(r.odds.median(), 2),
                     "won": int(r.won.sum()), "win rate": f"{r.won.mean():.1%}", "avg legs landed": round(r.legs_hit.mean(), 2),
                     "return per 1 staked": f"{profit.mean():+.0%}"})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = pd.concat([ticket_replay(7), ticket_replay(5)])
    with open(ROOT / "reports/leg_filters.md", "a") as f:
        f.write("\n## Weekend tickets 2019-2025: does re-checking odds before kick-off help?\n\n" + t.to_markdown(index=False) + "\n")
    print(t.to_string(index=False))
