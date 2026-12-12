"""Kelly on real data: Fama-French US market (CRSP value-weighted, with dividends) and 1-month T-bill, monthly."""
import csv, sys, numpy as np

def load(path):
    dates, mkt_rf, rf = [], [], []
    with open(path) as fh:
        for row in csv.reader(fh):
            if len(row) >= 5 and row[0].strip().isdigit() and len(row[0].strip()) == 6:
                dates.append(row[0].strip()); mkt_rf.append(float(row[1])/100); rf.append(float(row[4])/100)
            elif dates and (not row or not row[0].strip()):
                break                                    # monthly block ends; annual block follows
    return np.array(dates), np.array(mkt_rf), np.array(rf)

def kelly(excess, total):
    """f* = (mu - r) / sigma^2 from monthly simple returns, annualised (the 12s cancel)."""
    return excess.mean() / total.var(ddof=1)

def run(path, out):
    d, ex, rf = load(path)
    R = ex + rf                                          # total market return
    yrs = len(d) / 12
    res = {"first": d[0], "last": d[-1], "years": yrs}
    res["mu_minus_r"] = 12 * ex.mean(); res["sigma"] = np.sqrt(12) * R.std(ddof=1)
    res["f_full"] = kelly(ex, R)

    # 0. validation on simulated GBM with known answer
    rng = np.random.default_rng(1)
    mu, r, s = 0.10, 0.03, 0.18; f_true = (mu - r) / s**2
    n = len(d); est = []
    for _ in range(2000):
        Rs = np.exp((mu - s*s/2)/12 + s/np.sqrt(12)*rng.standard_normal(n)) - 1
        est.append(kelly(Rs - r/12, Rs))
    est = np.array(est)
    res["val_true"] = f_true; res["val_mean"] = est.mean(); res["val_p5"], res["val_p95"] = np.percentile(est, [5, 95])

    # 1. bootstrap the full-sample estimate
    B = 10000; idx = rng.integers(0, n, (B, n))
    fb = ex[idx].mean(axis=1) / R[idx].var(axis=1, ddof=1)
    res["boot_p5"], res["boot_p50"], res["boot_p95"] = np.percentile(fb, [5, 50, 95])
    res["boot_below1"] = (fb < 1).mean(); res["boot_above3"] = (fb > 3).mean()

    # 2. rolling ten-year estimates
    W = 120
    roll = np.array([kelly(ex[i-W:i], R[i-W:i]) for i in range(W, n+1)])
    res["roll_min"], res["roll_max"] = roll.min(), roll.max()
    res["roll_min_date"], res["roll_max_date"] = d[W-1+roll.argmin()], d[W-1+roll.argmax()]
    res["roll_neg_share"] = (roll < 0).mean()

    # 3. out of sample: estimate from data BEFORE each month (expanding window, 20-year minimum)
    start = 240
    f_hat = np.array([max(0.0, kelly(ex[:t], R[:t])) for t in range(start, n)])
    # same, but estimated from only the last ten years before each month
    f_hat10 = np.array([max(0.0, kelly(ex[t-W:t], R[t-W:t])) for t in range(start, n)])
    oos = {}
    def path(fs):
        V = [1.0]; dead = False
        for k, t in enumerate(range(start, n)):
            m = 1 + rf[t] + fs[k] * ex[t]
            if dead or m <= 0: dead = True; V.append(0.0); continue
            V.append(V[-1] * m)
        return np.array(V)
    strategies = {"Full Kelly": f_hat, "Half Kelly": 0.5*f_hat,
                  "Full Kelly (10-year window)": f_hat10, "Half Kelly (10-year window)": 0.5*f_hat10,
                  "100% in the market": np.ones(n-start),
                  "Full Kelly with hindsight": np.full(n-start, res["f_full"])}
    paths = {}
    for name, fs in strategies.items():
        V = path(fs); paths[name] = V
        peak = np.maximum.accumulate(V); dd = 1 - V/np.where(peak > 0, peak, 1)
        T = (n - start)/12
        g = np.log(V[-1])/T if V[-1] > 0 else -np.inf
        monthly = 1 + rf[start:] + fs*ex[start:]
        oos[name] = dict(final=V[-1], growth=g, maxdd=dd.max(), worst=monthly.min()-1,
                         worst_date=d[start + monthly.argmin()], avg_f=fs.mean(), max_f=fs.max())
    res["oos_start"] = d[start]; res["f_hat_first"] = f_hat[0]; res["f_hat_last"] = f_hat[-1]
    res["f_hat_min"], res["f_hat_max"] = f_hat.min(), f_hat.max()
    np.savez(out, dates=d, roll=roll, W=W, start=start, f_hat=f_hat, f_full=res["f_full"],
             fb=fb, **{k.replace(" ", "_").replace("%", "pct"): v for k, v in paths.items()})
    return res, oos

if __name__ == "__main__":
    res, oos = run(sys.argv[1], sys.argv[2])
    for k, v in res.items(): print(f"{k}: {v}")
    for k, v in oos.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
