"""Self-test of the API pipeline (pipeline.py). Run: python selftest.py  (from the parent: python -m app.selftest); exit code 1
if a check fails.

Uses only the bundled files (app/model, app/data), so it also checks a copied / deployed app.
1. features   COR15A's 28 inputs rebuilt by the API from (variant, model, mfg year + month, odometer, city, registration RTO,
              pickup date) equal the training inputs of all 5,484 training bikes (data/training_data.csv; category / m2w_model_id
              passed as stored: in training they come from the sheet / mapping, the API derives them; their agreement rate is
              reported), and the API's model price (incl. the 15% owner cut) equals the trained model's
2. new bikes  Evaluation Sheet 2 (98 bikes) + Data Sheet 2 (102 priced rows): the API reproduces COR15A's saved model price,
              registration passing, Day 1 rule, Day 1 cut, final price and the sheet's every-row reference (20 Nov run)
3. Day 1      every Inter State / Inter City row of Day 1 Logic.xlsx is reached by a bike of that city and passing, in every price
              band, with the sheet's amount; only Inter State amounts are taken off; band edges as the sheet (75k = 'Up to 75k')
4. rules      through the full API call, local / Inter City / no registration (no Day 1 cut): more km, more owners, an older mfg
              year or an earlier mfg month never gives a higher price, Low, High or ±5k band; 40 most common + 40 random catalogue
              models. Inter State passing is reported, not failed: the sheet's cut steps at the band edges (sheet logic)
5. dropdowns  every (mfg year, make, model, variant) the web form offers - mfg year first, then only what was on sale that year
              (launch .. discontinuation) - is accepted by the price pipeline, with and without the variant
6. corrections the correction file in use loads and every row names a catalogue model (a row that names none never applies);
              the logic on a test file: price = round(model price x (1 + a / 100)) for the row's make + model + location + age
              (spelling, case and 'Bengaluru' ignored), no row -> unchanged, a changed file is re-read, a broken file is refused
              (previous table kept), mfg_year-keyed files; order breaks caused by the factors in use are reported, not failed
7. HP + no-cut  cash and financed (−HP_FINANCED_CUT, ₹5,000) for local / Inter City / Inter State / no registration, plus the
              oldest year with 4 owners (cheap bikes): the Day 1 band and sheet cut do not depend on the HP status; the price takes
              the Day 1 + HP cuts unless the no-cut rule drops them (corrected price below NO_CUT_BELOW ₹10,000, or the cuts would
              bring the price to ₹0 or below: then no deduction at all, a Day 1 addition kept), checked against the rule written
              out here; the price is never ₹0 or below; Low, High and ±5k band move by the same cuts; each branch (cuts taken,
              below ₹10k, ₹0 or below, addition) is reached. The request accepts 'cash' / 'financed' in any case, blank = cash,
              anything else refused (pipeline and API request model)
Checks 1-5 and 7 run without correction factors (4 would otherwise test the business factors, not the pipeline).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pydantic import ValidationError

from pipeline import CITIES, Corrections, Engine, InputError, _norm, cut_rule, engine
from settings import HP_FINANCED_CUT, NO_CUT_BELOW, data_file

TOL_INR = 0.5


def variant_row(E: Engine, vid):
    r = E.cat.loc[vid]
    return r.iloc[0] if isinstance(r, pd.DataFrame) else r


def same(a: pd.Series, b: pd.Series, cat: bool) -> np.ndarray:
    if cat:
        return (a.map(lambda v: "missing" if pd.isna(v) else str(v)).values == b.map(lambda v: "missing" if pd.isna(v) else str(v)).values)
    u, v = pd.to_numeric(a, errors="coerce").to_numpy(float), pd.to_numeric(b, errors="coerce").to_numpy(float)
    return np.isclose(u, v) | (np.isnan(u) & np.isnan(v))


def none(v):
    return None if pd.isna(v) else v


def api_rows(E: Engine, x: pd.DataFrame, date_col: str, reg_col: str) -> pd.DataFrame:
    rows = []
    for t in x.itertuples(index=False):
        g = t._asdict()
        month = none(g["mfg_month"])
        rows.append(E.feature_rows(g["model_key"], variant_row(E, g["variant_id"]), g["variant_basis"], [g["mfg_year"]],
                                   None if month is None else int(month), none(g["odometer_km"]), g["city"], none(g[reg_col]),
                                   pd.Timestamp(g[date_col]).date(), override={"category": g["category"], "m2w_model_id": g["m2w_model_id"]}))
    return pd.concat(rows, ignore_index=True)


def check_features(E: Engine) -> bool:
    p = E.train
    f = api_rows(E, p, "pickup_date", "rto")
    ok = True
    for c in E.features:
        n = int((~same(f[c], p[c], c in E.cats)).sum())
        if n:
            ok = False
            print(f"  FAIL input {c}: {n} of {len(p)} bikes differ")
    mult = np.array([E.owner_mult(k) for k in p["owner_count"].fillna(1)])
    d = np.abs(np.round(E.predict_rows(f) * mult) - p["model_price"].to_numpy(float))
    print(f"[features] {len(p):,} training bikes: all {len(E.features)} inputs identical: {ok}; model price (with the owner cut) = "
          f"trained model's, max difference ₹{d.max():.2f}")
    cat_api = p.apply(lambda x: E.category(x.model_key, variant_row(E, x.variant_id)), axis=1)
    m2w_api = p["variant_id"].map(lambda v: variant_row(E, v).m2w_model_id)
    print(f"           API-derived category = training category for {100 * (cat_api == p['category']).mean():.1f}% of bikes; "
          f"m2w_model_id for {100 * (m2w_api == p['m2w_model_id']).mean():.1f}%")
    return ok and d.max() < TOL_INR


def check_new_bikes(E: Engine) -> bool:
    ep = pd.read_csv(data_file("selftest_eval"))
    f = api_rows(E, ep, "quote_date", "registration_rto")
    mult = np.array([E.owner_mult(k) for k in ep["owner_count"].fillna(1)])
    mp = np.round(E.predict_rows(f) * mult)
    d = [E.day1.cut(c, none(r), p) for c, r, p in zip(ep["city"], ep["registration_rto"], mp)]
    pt = [E.day1.pass_type(c, none(r)) for c, r in zip(ep["city"], ep["registration_rto"])]
    cut = np.array([x["cut"] for x in d])
    checks = {"model price": np.abs(mp - ep["expected_model_price"]) < TOL_INR,
              "passing": np.array(pt) == ep["expected_pass_type"].values,
              "Day 1 rule": np.array([x["rule"] for x in d]) == ep["expected_day1_rule"].values,
              "Day 1 cut": np.abs(cut - ep["expected_day1_cut"]) < TOL_INR,
              "final price": np.abs(mp + cut - ep["expected_price"]) < TOL_INR,
              "sheet rule (every row)": np.array([x["sheet_rule"] for x in d]) == ep["expected_sheet_rule"].values,
              "sheet amount (every row)": np.abs(np.array([x["sheet_amount"] for x in d]) - ep["expected_sheet_cut"]) < TOL_INR}
    ok = all(v.all() for v in checks.values())
    sets = ", ".join(f"{k} {v}" for k, v in ep["set"].value_counts().items())
    print(f"[new bikes] {len(ep)} bikes ({sets}): API = COR15A's saved run for " + ", ".join(f"{k} {int(v.sum())}/{len(v)}" for k, v in checks.items())
          + f"; max model price difference ₹{np.abs(mp - ep['expected_model_price']).max():.2f}; Day 1 Inter State cuts "
          f"{int((cut != 0).sum())}, Inter City sheet amounts shown only {int(sum(x['sheet'] == 'Inter City' and x['sheet_amount'] != 0 for x in d))}")
    for k, v in checks.items():
        for i in np.where(~v)[0][:5]:
            print(f"  FAIL {k}: {ep.at[i, 'set']} row {ep.at[i, 'row']}")
    # the saved run had no no-cut rule (3 Dec 2026): how many of its prices the API now gives differently (cash bikes)
    moved = [i for i, (p, x) in enumerate(zip(mp, cut)) if cut_rule(float(p), float(x), 0.0)[2]]
    print(f"            no-cut rule (added 3 Dec, not in the saved run): the API now leaves the Day 1 cut off {len(moved)} of these "
          f"{len(ep)} bikes (price below ₹{NO_CUT_BELOW:,.0f}, or the cut would bring it to ₹0 or below; reported)")
    return ok


def check_day1(E: Engine) -> bool:
    D = E.day1
    reg_of = {"Mumbai": "MH01", "Pune": "MH12", "Bengaluru": "KA01", "Delhi": "DL01", "Rest of Maharashtra": "MH20"}
    assert 20 not in D.rto_of["Mumbai"] | D.rto_of["Pune"]
    prices = [b - 1 for b in D.bands] + [D.bands[-1] + 100_000]
    bad, n = [], 0
    for (loc, key), (sheet, amounts) in D.rules.items():
        reg = f"MH{int(key.split()[1]):02d}" if key.startswith("MH ") else reg_of[key]
        city = "Bangalore" if loc == "Bengaluru" else loc
        for b, p in enumerate(prices):
            x = D.cut(city, reg + "AB1234", p)
            n += 1
            want_cut = amounts[b] if sheet == "Inter State" else 0.0
            if x["sheet"] != sheet or x["sheet_amount"] != amounts[b] or x["cut"] != want_cut or x["band"] != D.labels[b]:
                bad.append(f"{loc} / {key} / {D.labels[b]}: {x}")
    edges = [D.band_of(b) == i and D.band_of(b + 1) == i + 1 for i, b in enumerate(D.bands)]
    print(f"[Day 1] {len(D.rules)} sheet rows x {len(prices)} price bands = {n} cases: {n - len(bad)} give the sheet amount "
          f"(Inter State taken off, Inter City shown only); band edges as the sheet: {all(edges)}")
    for b in bad[:10]:
        print("  FAIL", b)
    return not bad and all(edges)


def check_rules(E: Engine, quote=dt.date(2026, 11, 26)) -> bool:
    rng = np.random.default_rng(7)
    keys = list(E.train_bikes.index[:40]) + list(rng.choice(E.cat["model_key"].unique(), 40, replace=False))
    regs = {"Pune": [None, "MH12AB1234", "MH02AB1234", "MH20AB1234"], "Mumbai": [None, "MH02AB1234", "MH12AB1234", "MH20AB1234"],
            "Bangalore": [None, "KA01AB1234", "KA20AB1234"], "Delhi": [None, "DL01AB1234"]}
    inter_state = {"Pune": "KA01AB1234", "Mumbai": "DL01AB1234", "Bangalore": "MH02AB1234", "Delhi": "MH12AB1234"}
    viol, checks, is_steps, is_rev = [], 0, 0, []
    for mk in keys:
        vs = E.variants(mk)
        v = vs[int(rng.integers(len(vs)))]
        years = [y for y in E.years(mk, v["variant_id"]) if y <= quote.year]
        if not years:
            continue
        make, city = E.make_of[mk], str(rng.choice(CITIES))
        reg = regs[city][int(rng.integers(len(regs[city])))]
        y0 = years[len(years) // 2]
        mon = int(rng.integers(1, 13)) if y0 < quote.year else None
        P = lambda y=y0, o=1, km=20_000, m=mon, r=reg: E.price(make, mk, v["variant_id"], y, o, km, city, quote, mfg_month=m, registration=r)  # noqa: E731
        kms = [0, 1_000, 5_000, 10_000, 20_000, 30_000, 50_000, 80_000, 120_000, 150_000, 200_000, 400_000]
        months = range(1, 13) if y0 < quote.year else range(1, quote.month + 1)
        years = [y for y in years if mon is None or y < quote.year or mon <= quote.month]   # no month after the quote date
        series = {
            "odometer": [P(km=km) for km in kms],
            "owners": [P(o=o) for o in (1, 2, 3, 4)],
            "mfg year (older first)": [P(y=y) for y in sorted(years)],
            "mfg year, no odometer": [P(y=y, km=None) for y in sorted(years)],
            "mfg month (earlier first)": [P(m=m) for m in months],
        }
        for name, res in series.items():
            assert all(r["day1"]["cut"] == 0 for r in res)
            sign = 1 if name.startswith("mfg") else -1          # price should rise with year / month, fall with km / owners
            for key, get in (("price", lambda r: r["predicted_price"]), ("Low", lambda r: r["model_range"]["low"]),
                             ("High", lambda r: r["model_range"]["high"]), ("±5k low", lambda r: r["price_band_5k"]["low"])):
                vals = np.array([get(r) for r in res])
                checks += max(len(vals) - 1, 0)
                if (np.diff(vals) * sign < -TOL_INR).any():
                    viol.append(f"{mk} / {v['variant']} / {city} / {reg}: {name} -> {key} {vals.tolist()}")
        # Inter State passing: the Day 1 cut steps by the band of the model price (reported only)
        res = [P(y=y, r=inter_state[city]) for y in sorted(years)]
        vals = np.array([r["predicted_price"] for r in res])
        is_steps += max(len(vals) - 1, 0)
        if (np.diff(vals) < -TOL_INR).any():
            k = int(np.argmax(np.diff(vals) < -TOL_INR))
            is_rev.append(f"{mk} {city} {inter_state[city][:4]}: {sorted(years)[k]} ₹{vals[k]:,.0f} ({res[k]['day1']['price_band']}) > "
                          f"{sorted(years)[k + 1]} ₹{vals[k + 1]:,.0f} ({res[k + 1]['day1']['price_band']})")
    print(f"[rules] {len(keys)} bike models, {checks:,} neighbouring steps (km 0-400k, owners 1-4, every catalogue mfg year, mfg "
          f"month 1-12; local / Inter City / no registration): {len(viol)} steps against the depreciation order")
    for v in viol[:10]:
        print("  FAIL", v)
    print(f"        Inter State passing (Day 1 cut on top): {len(is_rev)} of {is_steps:,} mfg-year steps go against the order where "
          "the model price crosses a Day 1 band edge (the sheet's cut is a step per band; reported, not failed)")
    for v in is_rev[:3]:
        print("        e.g.", v)
    return not viol


def check_dropdowns(E: Engine) -> bool:
    bad, n = [], 0
    for y in E.years():
        for make in E.makes(y):
            for m in E.models(make, y):
                vs = E.variants(m["model_key"], y)
                if not vs:
                    bad.append(f"{y} {m['model_key']}: model listed without variants")
                for vid in [None] + [v["variant_id"] for v in vs]:
                    n += 1
                    try:
                        E.resolve_variant(m["model_key"], vid, y)
                    except InputError as e:
                        bad.append(f"{y} {m['model_key']} {vid}: {e}")
    print(f"[dropdowns] {len(E.years())} mfg years, {n:,} offered (year, model, variant / base variant) choices: "
          f"{len(bad)} not accepted by the price pipeline")
    for b in bad[:10]:
        print("  FAIL", b)
    return not bad


@contextlib.contextmanager
def corrections_from(E: Engine, path: Path):
    """Use another correction file for a while (a missing file = no corrections)."""
    saved = E.corrections
    E.corrections = Corrections(path, saved.known, CITIES)
    try:
        yield E.corrections
    finally:
        E.corrections = saved


def check_corrections(E: Engine, quote=dt.date(2026, 11, 26)) -> bool:
    ok = True
    cur = E.corrections.current()
    print(f"[corrections] file in use: {cur.path.name} ({'exists' if cur.path.exists() else 'missing: no corrections'}), "
          f"{len(cur.rows)} rows keyed by make + model + location + {cur.by}; rows naming no catalogue model: {len(cur.unmatched)}"
          + (f"; load error: {cur.error}" if cur.error else ""))
    for r in cur.unmatched[:10]:
        ok = False
        print(f"  FAIL line {r['line']}: {r['make']} / {r['model']} is not a catalogue model, the row never applies")
    if cur.error:
        ok = False
    # ---- the logic, on a test file
    mk, key, vid, y = "Royal Enfield", "royalenfield|classic 350", "BW-V136", 2020
    P = lambda city="Pune", year=y: E.price(mk, key, vid, year, 1, 18_000, city, quote, mfg_month=8)  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "selftest-corrections.csv"
        with corrections_from(E, Path(td) / "none.csv"):
            base = {c: P(c)["price_steps"]["model_price"] for c in ("Pune", "Bangalore", "Mumbai")}
            raw = {c: float(np.round(E.predict_rows(E.feature_rows(key, variant_row(E, vid), "matched_variant", [y], 8, 18_000, c, None,
                                                                    quote)))[0]) for c in ("Pune", "Bangalore", "Mumbai")}
        f.write_text("Make,Model,Age,Location,Correction Factor\n"
                     f"ROYAL ENFIELD,classic-350,{quote.year - y},Pune,10\nRoyal Enfield,Classic 350,{quote.year - y},Bengaluru,-5%\n",
                     encoding="utf-8")
        cases = []
        with corrections_from(E, f) as C:
            want = lambda c, a: round(float(np.round(raw[c] * (1 + a / 100))), -2)  # noqa: E731
            cases += [("+10%, spelling / case ignored", P("Pune")["predicted_price"], want("Pune", 10)),
                      ("-5%, 'Bengaluru' = Bangalore, '5%' read", P("Bangalore")["predicted_price"], want("Bangalore", -5)),
                      ("no row for the location -> unchanged", P("Mumbai")["predicted_price"], base["Mumbai"]),
                      ("no row for the age -> unchanged", P("Pune", y + 1)["correction"]["correction_pct"], 0.0)]
            time.sleep(0.01)
            f.write_text(f.read_text(encoding="utf-8").replace(",Pune,10", ",Pune,20"), encoding="utf-8")
            cases.append(("changed file re-read (+20%)", P("Pune")["predicted_price"], want("Pune", 20)))
            time.sleep(0.01)
            f.write_text("make,model,age,location,correction_factor\nHonda,Shine,x,Pune,abc\n", encoding="utf-8")
            r = P("Pune")
            cases.append(("broken file refused, previous table kept", r["predicted_price"], want("Pune", 20)))
            cases.append(("broken file reported", bool(C.error) and any("not reloaded" in w for w in r["warnings"]), True))
            time.sleep(0.01)
            f.write_text(f"make,model,mfg_year,location,correction_factor\nRoyal Enfield,Classic 350,{y},Pune,7\n", encoding="utf-8")
            cases.append(("mfg_year-keyed file", P("Pune")["predicted_price"], want("Pune", 7)))
    for name, got, exp in cases:
        good = got == exp
        ok &= good
        if not good:
            print(f"  FAIL {name}: got {got}, expected {exp}")
    print(f"              logic on a test file: {sum(g == e for _, g, e in cases)} of {len(cases)} cases right "
          "(price = model price x (1 + a / 100), key make + model + location + age)")
    # ---- order breaks caused by the factors in use (reported only)
    by_name = {(_norm(E.make_of[k]), _norm(n)): k for k in E.make_of.index for n in E.model_names(k)}
    breaks, steps = [], 0
    for make, model, city in {(r["make"], r["model"], r["location"]) for r in cur.rows if r not in cur.unmatched}:
        k = by_name[(_norm(make), _norm(model))]
        years = sorted(y_ for y_ in E.years(k) if y_ <= quote.year)       # base variant, 1 owner, 20,000 km, no registration
        vals = np.array([E.price(E.make_of[k], k, None, y_, 1, 20_000, city, quote)["predicted_price"] for y_ in years])
        steps += len(vals) - 1
        breaks += [f"{make} {model} {city}: {years[j]} ₹{vals[j]:,.0f} > {years[j + 1]} ₹{vals[j + 1]:,.0f}"
                   for j in np.where(np.diff(vals) < 0)[0]]
    print(f"              factors in use: {len(breaks)} of {steps} mfg-year steps put an older bike above a newer one (reported, not failed)")
    for b in breaks[:5]:
        print("              e.g.", b)
    return ok


def check_hp(E: Engine, quote=dt.date(2026, 11, 26)) -> bool:
    from main import Bike                     # the API request model (no side effects on import)
    rng = np.random.default_rng(11)
    regs = {"Pune": [None, "MH12AB1234", "MH02AB1234", "KA01AB1234"], "Mumbai": [None, "MH02AB1234", "MH12AB1234", "DL01AB1234"],
            "Bangalore": [None, "KA01AB1234", "MH02AB1234"], "Delhi": [None, "DL01AB1234", "MH12AB1234"]}
    inter_state = {"Pune": "KA01AB1234", "Mumbai": "DL01AB1234", "Bangalore": "MH02AB1234", "Delhi": "MH12AB1234"}
    tol = 0 if HP_FINANCED_CUT % 200 == 0 else 100            # ₹100 rounding (half to even) is exact for cuts in steps of ₹200
    keys = list(E.train_bikes.index[:20]) + list(rng.choice(E.cat["model_key"].unique(), 20, replace=False))
    bad, n, edge = [], 0, 0
    seen = {"cuts taken": 0, "below ₹10k": 0, "₹0 or below": 0, "Day 1 addition kept": 0}
    get = {"price": lambda r: r["predicted_price"], "Low": lambda r: r["model_range"]["low"], "High": lambda r: r["model_range"]["high"],
           "±5k low": lambda r: r["price_band_5k"]["low"], "±5k high": lambda r: r["price_band_5k"]["high"]}
    taken = lambda r: r["day1"]["cut"] + r["hp"]["cut"]  # noqa: E731

    def rule_check(tag, r, hp_want):
        """one response against the no-cut rule written out here (on the corrected price as shown, to ₹100)"""
        nonlocal edge
        corr, d1, hp = r["price_steps"]["corrected_price"], r["day1"]["cut_before_rule"], r["hp"]["cut_before_rule"]
        why = r["cut_rule"]["why"]
        if hp != hp_want or r["price_steps"]["hp_cut"] != r["hp"]["cut"] or r["price_steps"]["day1_cut"] != r["day1"]["cut"]:
            bad.append(f"{tag}: HP / step fields {r['hp']} {r['price_steps']}")
        if d1 < 0 or hp < 0:
            want = "below_min_price" if corr < NO_CUT_BELOW else "zero_or_below" if corr + d1 + hp <= 0 else None
            if why != want:
                if abs(corr + d1 + hp) <= 100:        # the API tests the unrounded price: ₹100 of rounding at the ₹0 edge
                    edge += 1
                else:
                    bad.append(f"{tag}: corrected ₹{corr:,.0f}, Day 1 {d1:,.0f}, HP {hp:,.0f} -> rule {why}, expected {want}")
        elif why is not None:
            bad.append(f"{tag}: no deduction, but the rule says {why}")
        want_taken = (max(d1, 0.0), 0.0) if why else (d1, hp)
        if (r["day1"]["cut"], r["hp"]["cut"]) != want_taken or r["cut_rule"]["cuts_dropped"] != (why is not None):
            bad.append(f"{tag}: cuts taken {r['day1']['cut']} / {r['hp']['cut']}, expected {want_taken} ({why})")
        if abs(r["predicted_price"] - (corr + taken(r))) > 100 or r["predicted_price"] <= 0:
            bad.append(f"{tag}: price ₹{r['predicted_price']:,.0f} != corrected ₹{corr:,.0f} + cuts taken {taken(r):,.0f} (or ₹0 or below)")
        if corr < NO_CUT_BELOW and r["predicted_price"] < corr:
            bad.append(f"{tag}: corrected ₹{corr:,.0f} below ₹{NO_CUT_BELOW:,.0f} but the price ₹{r['predicted_price']:,.0f} is lower")
        seen["below ₹10k"] += why == "below_min_price"
        seen["₹0 or below"] += why == "zero_or_below"
        seen["cuts taken"] += why is None and (d1 < 0 or hp < 0)
        seen["Day 1 addition kept"] += d1 > 0 and r["day1"]["cut"] == d1

    for mk in keys:
        years = [y for y in E.years(mk) if y <= quote.year]
        if not years:
            continue
        city = str(rng.choice(CITIES))
        bikes = [(years[int(rng.integers(len(years)))], int(rng.integers(1, 3)), reg) for reg in regs[city]]
        bikes += [(min(years), 4, reg) for reg in (None, inter_state[city])]            # cheap: oldest year, 4 owners
        for y, owners, reg in bikes:
            args = (E.make_of[mk], mk, None, y, owners, 20_000, city, quote)
            cash, fin = (E.price(*args, registration=reg, hp_status=s) for s in ("cash", "financed"))
            n += 1
            tag = f"{mk} {y} {owners} own {city} {reg}"
            rule_check(tag + " cash", cash, 0.0)
            rule_check(tag + " financed", fin, -HP_FINANCED_CUT)
            for name, g in get.items():                  # financed - cash = the difference of the cuts taken, on every number
                if abs(g(fin) - g(cash) - (taken(fin) - taken(cash))) > tol:
                    bad.append(f"{tag}: {name} cash ₹{g(cash):,.0f} financed ₹{g(fin):,.0f}, cuts taken {taken(cash)} / {taken(fin)}")
            if (cash["day1"]["cut_before_rule"], cash["day1"]["price_band"]) != (fin["day1"]["cut_before_rule"], fin["day1"]["price_band"]):
                bad.append(f"{tag}: Day 1 band / sheet cut changed by the HP status")
            if (cash["hp"]["status"], fin["hp"]["status"]) != ("cash", "financed"):
                bad.append(f"{tag}: hp status fields {cash['hp']} {fin['hp']}")
    for k, v in seen.items():
        if not v:
            bad.append(f"the no-cut rule branch '{k}' was not reached by any bike: the check does not test it")
    # inputs: pipeline and API request model
    one = ("Royal Enfield", "royalenfield|classic 350", "BW-V136", 2020, 1, 18_000, "Pune", quote)
    cases = [("pipeline 'Financed' (case)", E.price(*one, hp_status="Financed")["hp"]["status"], "financed"),
             ("pipeline default = cash", E.price(*one)["hp"]["cut"], 0.0)]
    try:
        E.price(*one, hp_status="loan")
        cases.append(("pipeline refuses 'loan'", "accepted", "refused"))
    except InputError:
        cases.append(("pipeline refuses 'loan'", "refused", "refused"))
    body = dict(make="Royal Enfield", model_key="royalenfield|classic 350", mfg_year=2020, odometer_km=18_000, city="Pune")
    cases += [(f"API hp_status {v!r}", Bike(**body, **({} if v == "missing" else {"hp_status": v})).hp_status, want)
              for v, want in (("missing", "cash"), (None, "cash"), ("", "cash"), (" FINANCED ", "financed"), ("Cash", "cash"))]
    try:
        Bike(**body, hp_status="loan")
        cases.append(("API refuses 'loan'", "accepted", "refused"))
    except ValidationError:
        cases.append(("API refuses 'loan'", "refused", "refused"))
    B = NO_CUT_BELOW                          # the rule at its edges (cut_rule: corrected price, Day 1 cut, HP cut)
    cases += [("rule: ₹100 below the minimum -> no cut", cut_rule(B - 100, -10_000, -5_000), (0.0, 0.0, "below_min_price")),
              ("rule: ₹49 below the minimum shows as the minimum -> cut", cut_rule(B - 49, -1_000, 0.0), (-1_000, 0.0, None)),
              ("rule: cuts to exactly ₹0 -> no cut", cut_rule(B + 5_000, -B, -5_000), (0.0, 0.0, "zero_or_below")),
              ("rule: ₹100 left -> cuts taken", cut_rule(B + 5_100, -B, -5_000), (-B, -5_000, None)),
              ("rule: Day 1 addition kept under the minimum", cut_rule(B - 2_000, 5_000, -5_000), (5_000, 0.0, "below_min_price")),
              ("rule: nothing to deduct", cut_rule(B - 5_000, 0.0, 0.0), (0.0, 0.0, None))]
    for name, got, exp in cases:
        if got != exp:
            bad.append(f"{name}: got {got!r}, expected {exp!r}")
    print(f"[hp + no-cut] {n} bikes x cash / financed (HP −₹{HP_FINANCED_CUT:,.0f}): price, Low, High, ±5k band = corrected + the "
          f"cuts taken, Day 1 band unchanged, no price ₹0 or below; " + ", ".join(f"{k} {v}" for k, v in seen.items())
          + f" (responses); {edge} at the ₹100 rounding edge; {len(cases)} input cases; {len(bad)} failures")
    for b in bad[:10]:
        print("  FAIL", b)
    return not bad


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    E = engine()
    with tempfile.TemporaryDirectory() as td, corrections_from(E, Path(td) / "no-corrections.csv"):
        results = [check_features(E), check_new_bikes(E), check_day1(E), check_rules(E), check_dropdowns(E), check_hp(E)]
    results.append(check_corrections(E))
    print("SELFTEST", "PASSED" if all(results) else "FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
