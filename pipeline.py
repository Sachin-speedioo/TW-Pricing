"""Pricing pipeline behind the API: form inputs + registration -> COR15A's 28 inputs -> model price -> correction -> Day 1 cut ->
HP cut -> price, ±₹5k band
and the model's range.

Model and data come from app/model (manifest.json names the files) and app/data (see app/settings.py); nothing outside app/ is
read, and nothing is written. Bundled by scripts/export_app_bundle_cor15a.py: COR15A (scripts/cor15a_age.py, trained 20 Nov 2026 on
5,484 Speedioo bikes + scraped listings), the catalogue (master_2w_clean.csv, model_key precomputed), the popularity classes, the
model's training bikes, and the rules of Day 1 Logic.xlsx (data/day1_rules.json).

Price = model price x (1 + correction / 100) + Day 1 cut + HP cut
  model price   exp(CatBoost output + y0) x 0.85^(owners - 1): the model learned 1-owner prices, each extra owner takes 15% off
                (a 3rd owner twice); whole rupees, as in the experiment
  correction    x = x + x * a / 100 (user request 26 Nov 2026): a = correction_factor (%) of the row of data/corrections.csv
                (TWR_CORRECTIONS_FILE) for make + model + location + age (age = quote year - mfg year; or a mfg_year column);
                no row -> 0. Kept as a dict, re-read when the file changes (class Corrections)
  Day 1 cut     Day 1 Logic.xlsx, Inter State rows only (bike city x registration passing x price band of the corrected price). The
                Inter City rows (Mumbai <-> Pune, rest of Maharashtra) are not taken off: the model learned that passing from past
                purchases; their amount is returned as a reference (day1.sheet_amount). User's choice, 26 Nov 2026.
  HP cut        hp_status 'cash' -> 0; 'financed' (bought on a loan, hypothecation on the RC) -> −₹3,000 (user request 2 Dec 2026, ₹5,000 -> ₹3,000 on 3 Dec;
                TWR_HP_FINANCED_CUT). Flat, after the Day 1 cut; the Day 1 band still comes from the corrected price.
  no-cut rule   (user request 3 Dec 2026) the Day 1 and HP deductions are not taken at all when the corrected price (to ₹100) is
                below ₹10,000 (TWR_NO_CUT_BELOW), or when taking them would bring the price (to ₹100) to ₹0 or below. Only
                deductions are dropped: a Day 1 addition (Delhi bike, Pune / Bengaluru passing) is kept (function cut_rule).
The 28 model inputs, built exactly as in training (notebooks/catboost_price_model.ipynb data cell + scripts/cor15a_age.py):
  variant   v_ex_showroom, v_engine_cc, v_power_bhp, v_mileage_kmpl, v_segment, v_status, v_year_start, m2w_model_id, make
            from the catalogue row (data/catalogue.csv); cc / power / mileage missing -> the model's median (as in training)
  model     m_exsh_median / min / max, m_on_sale: aggregates over the model's non-upcoming variants
  age       age_exact = (quote date - manufacture date) / 365.25 days, never below 0; manufacture date = the 15th of the mfg month,
            or 1 July of the mfg year when the month is not given (training: the Vahan month when known, else 1 July). The quote
            date is the pickup date (default today: "no pickup date -> current date"). Older = never dearer (monotonic).
  derived   model_years_on_market = quote year - the model's first catalogue year; years_since_discontinued = quote year -
            discontinued year (0 when the variant is on sale)
  defaults  variant not known -> the model's cheapest variant valid for the year (variant_basis 'model_base_variant', as in
            training); category -> the model's most common category in the training data (else EV / Scooter / Bike from the
            catalogue); popularity_class -> scraped-listing class of the model (missing when unknown)
  city      city_mumbai / city_pune / city_bangalore / city_delhi: 0/1, the bike's city
  passing   pass_other_metro / pass_rest_of_state / pass_other_state: 0/1 from the registration's state + RTO code vs the bike's
            city (Mumbai RTOs and Pune RTOs as listed in the Day 1 sheet, Bengaluru RTOs assumed); local or no registration = all
            0 (as in training)
  odometer  readings the training data would call implausible (> 150,000 km, > 40,000 km/yr, < 300 km/yr at age >= 1; age as the
            training notebook counts it, quote year + (month - 1) / 12 - (mfg year + 0.5)) are held at the nearest plausible value
            with a warning, so more km never gives a higher price; blank = unknown (as in training)
  Owners and the mfg year are not model inputs: owners act through the fixed 15% cut, the year through age_exact.
Dropdowns (mfg year first): a variant is offered from 1 year before its launch to 1 year after its discontinuation (on sale ->
  this year). Launch = the earlier of the catalogue start year and bmc_launch_date; discontinuation = the later of
  bmc_discontinued_date and the catalogue end year. Kept inside the window the model accepts (year_start - 3 .. year_end + 3).
Range: Low / High = model price x exp(-/+ w), w per age band of age_exact (split-conformal on COR15A's unseen test set), made
  monotonic over mfg year (envelope: the range can only widen, never move against the depreciation order), then the Day 1 and HP
  cuts are added like the price (the cuts the price takes: none when the no-cut rule drops them).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from settings import HP_FINANCED_CUT, MODEL_DIR, NO_CUT_BELOW, corrections_file, data_file, manifest

log = logging.getLogger("uvicorn.error")

MAN = manifest()
MODEL_NAME = MAN["name"]
BAND_INR = int(MAN["price_band_inr"])
OWNER_CUT = float(MAN["owner_cut"])
CITIES, CITY_COLS, PASS_COLS = list(MAN["cities"]), list(MAN["city_columns"]), list(MAN["passing_columns"])
AGE = MAN["age_feature"]
AGE_BANDS = [("0-3 yrs", 3), ("3-6 yrs", 6), ("6-9 yrs", 9), ("9+ yrs", np.inf)]
ODO_MAX, ODO_MAX_PER_YEAR, ODO_MIN_PER_YEAR = 150_000, 40_000, 300          # the training notebook's plausibility rules
YEAR_TOL = 3                                                                 # config.yaml variant_matching tolerance_years
AVAIL_MARGIN = 1                                                             # dropdowns: years around launch / discontinuation
FIRST_YEAR = 1990
NO_MONTH = (7, 1)                                                            # month unknown: 1 July (mid-year), as in training
TM_LEVELS = [(["mfg_year", "model_key", "variant_id", "city"], 3, "year + model + variant + city"),
             (["mfg_year", "model_key", "variant_id"], 3, "year + model + variant"),
             (["mfg_year", "model_key"], 3, "year + model"),
             (["mfg_year", "model_key"], 1, "year + model (1-2 bikes)")]
PASS_TXT = {"local": "Local passing", "other_metro": "Other big city, same state (Mumbai <-> Pune)",
            "rest_of_state": "Rest of the state (Maharashtra outside Mumbai / Pune; Karnataka outside Bengaluru)",
            "other_state": "Other state", "unknown": "No registration (priced as local)"}
HP_STATUSES = ("cash", "financed")                                           # cash: no cut; financed: −HP_FINANCED_CUT


def hp_cut_of(hp_status: str) -> float:
    """The HP (hypothecation) cut in rupees: 0 for a bike bought in cash, −HP_FINANCED_CUT for a financed one."""
    return -HP_FINANCED_CUT if hp_status == "financed" else 0.0


def cut_rule(corrected: float, day1_cut: float, hp_cut: float) -> tuple[float, float, str | None]:
    """The no-cut rule (user request 3 Dec 2026) -> (Day 1 cut taken, HP cut taken, why the deductions were dropped or None).
    The deductions (negative amounts) are all dropped when the corrected price, to ₹100 as shown, is below NO_CUT_BELOW
    ('below_min_price'), or when the price after the cuts, to ₹100 as returned, would be ₹0 or below ('zero_or_below'). A Day 1
    addition (positive amount) is never dropped."""
    if day1_cut >= 0 and hp_cut >= 0:
        return day1_cut, hp_cut, None
    if round(corrected, -2) < NO_CUT_BELOW:
        why = "below_min_price"
    elif round(corrected + day1_cut + hp_cut, -2) <= 0:
        why = "zero_or_below"
    else:
        return day1_cut, hp_cut, None
    return max(day1_cut, 0.0), max(hp_cut, 0.0), why


class InputError(ValueError):
    """Bad request input (unknown make / model / variant, year outside the catalogue window, ...)."""


def _num(v):
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    return v.item() if hasattr(v, "item") else v


# ---------------------------------------------------------------------------------------------------------------- Day 1 / RTO
class Day1:
    """Registration passing and the Day 1 Logic.xlsx cut, as scripts/city_owner_day1.py (passing_of, day1) and
    scripts/cor15_owner_rto.py (pass_type, interstate) apply them."""
    STATE = {"Mumbai": "MH", "Pune": "MH", "Bengaluru": "KA", "Delhi": "DL", "Rest of Maharashtra": "MH",
             "Karnataka outside Bengaluru": "KA"}

    def __init__(self, j: dict):
        self.j = j
        self.bands, self.labels = list(j["bands_upper_inr"]), list(j["band_labels"])
        self.rules = {(r["location"], r["key"]): (r["sheet"], [float(a) for a in r["amounts"]]) for r in j["rows"] if r["key"]}
        self.rto_of = {"Mumbai": set(j["mumbai_rto"]), "Pune": set(j["pune_rto"])}
        self.blr = set(j["bengaluru_rto"])

    @staticmethod
    def loc(city: str) -> str:
        return "Bengaluru" if city == "Bangalore" else city

    def passing_of(self, reg) -> tuple[str, str]:
        """(passing city or group, RTO code like 'MH 12') from a registration number; no state + RTO code -> unknown."""
        s = re.sub(r"[^A-Z0-9]", "", reg.upper()) if isinstance(reg, str) else ""
        m = re.match(r"^([A-Z]{2})(\d{1,2})", s)
        if not m:
            return "unknown (no registration)", ""
        st, no = m.group(1), int(m.group(2))
        code = f"{st} {no}"
        if st == "MH":
            return ("Mumbai" if no in self.rto_of["Mumbai"] else "Pune" if no in self.rto_of["Pune"] else "Rest of Maharashtra"), code
        if st == "KA":
            return ("Bengaluru" if no in self.blr else "Karnataka outside Bengaluru"), code
        if st == "DL":
            return "Delhi", code
        return f"other state ({st})", code

    def pass_type(self, city, reg) -> str:
        """local / other_metro / rest_of_state / other_state / unknown, relative to the bike's city."""
        loc = self.loc(city)
        pas, code = self.passing_of(reg)
        if pas.startswith("unknown"):
            return "unknown"
        if pas == loc:
            return "local"
        if (self.STATE.get(pas) or code.split()[0]) != self.STATE[loc]:
            return "other_state"
        return "other_metro" if pas in ("Mumbai", "Pune") else "rest_of_state"

    def band_of(self, price) -> int:
        return int(np.searchsorted(self.bands, price, side="left"))

    def match(self, city, reg) -> dict:
        """The sheet row for a bike in this city with this registration (any sheet), before the price band: passing, RTO code,
        sheet ('Inter City' / 'Inter State' / None), the row's amounts by band, the sheet's rule text and COR15A's rule text."""
        loc = self.loc(city)
        pas, code = self.passing_of(reg)
        key, covered, rule = None, False, ""
        if loc in ("Mumbai", "Pune") and pas in ("Mumbai", "Pune", "Rest of Maharashtra"):
            k = code if (loc, code) in self.rules else "Rest of Maharashtra" if pas == "Rest of Maharashtra" else None
            if k:
                key, covered, rule = k, True, f"Inter City: bike in {loc}, {k} passing"
            elif pas == loc:
                covered, rule = True, f"local passing ({code})"
            else:
                rule = f"no Day 1 rule: bike in {loc}, {code} passing"
        elif pas == loc:
            covered, rule = True, f"local passing ({code})"
        elif (loc, pas) in self.rules:
            key, covered, rule = pas, True, f"Inter State: bike in {loc}, {pas} passing"
        else:
            rule = f"no Day 1 rule: bike in {loc}, {pas} passing" + (f" ({code})" if code else "")
        sheet, amounts = self.rules[(loc, key)] if key else (None, None)
        applied_rule = rule
        if sheet == "Inter City":
            if pas == loc:                            # the Inter City table also lists the city's own RTOs (no cut)
                applied_rule = f"local passing ({code})"
            else:
                applied_rule = rule.replace("Inter City:", "Inter City (learned by the model, no sheet cut):")
        return dict(passing=pas, rto=code, covered=covered, sheet=sheet, amounts=amounts, sheet_rule=rule, rule=applied_rule,
                    applied=sheet == "Inter State")

    def cut(self, city, reg, price) -> dict:
        """COR15A's Day 1 cut at this model price: Inter State rows only; an Inter City row gives no cut (the model learned
        that passing), its amount is kept as the reference 'sheet_amount'."""
        m = self.match(city, reg)
        b = self.band_of(price)
        sheet_amount = m["amounts"][b] if m["amounts"] else 0.0
        return dict(m, band=self.labels[b], sheet_amount=sheet_amount, cut=sheet_amount if m["applied"] else 0.0)

    def table(self) -> dict:
        rows = [dict(r, applied=bool(r["key"]) and r["sheet"] == "Inter State") for r in self.j["rows"]]
        return {k: v for k, v in self.j.items() if k != "rows"} | {"rows": rows}


# ---------------------------------------------------------------------------------------------------------------- corrections
def _norm(s) -> str:
    """'Royal Enfield' / 'royal-enfield' / 'ROYALENFIELD' -> 'royalenfield' (case, spaces and punctuation ignored)."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


CITY_ALIAS = {"bengaluru": "bangalore", "blr": "bangalore", "bombay": "mumbai", "poona": "pune", "newdelhi": "delhi"}


class Corrections:
    """Correction factors on top of the model price (user request 26 Nov 2026): x = x + x * a / 100, a = correction_factor (%).

    CSV columns (header names: case, spaces and '_' ignored): make, model, age (whole years = quote year - mfg year) or mfg_year,
    location, correction_factor (percent: 5 = +5%, -3 = -3%; '5%' also read). Kept as a dict {make|model|location|age: a}; a
    request whose key is not in it gets no correction. Model = the catalogue model name ('Classic 350') or the model part of
    model_key ('classic 350'). The file is re-read when it changes (no restart); a file with errors is refused as a whole (at
    start-up: the API does not start; later: the previous table stays in use and the error is reported)."""
    NEED = ("make", "model", "location", "correctionfactor")

    def __init__(self, path: Path, known_models: set[tuple[str, str]], cities: list[str]):
        self.path, self.known = Path(path), known_models
        self.cities = {_norm(c): c for c in cities}
        self.table, self.rows, self.unmatched, self.by = {}, [], [], "age"
        self.error, self.loaded_at, self.mtime = None, None, None
        self._lock = threading.Lock()
        self.reload(strict=True)

    @staticmethod
    def loc_norm(location) -> str:
        n = _norm(location)
        return CITY_ALIAS.get(n, n)

    @classmethod
    def key(cls, make, model, location, when) -> str:
        return f"{_norm(make)}|{_norm(model)}|{cls.loc_norm(location)}|{int(when)}"

    def _stamp(self):
        return self.path.stat().st_mtime_ns if self.path.exists() else None

    def _read(self):
        if not self.path.exists():
            return {}, [], [], "age"
        df = pd.read_csv(self.path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        cols = {_norm(c): c for c in df.columns}
        miss = [c for c in self.NEED if c not in cols]
        has = [c for c in ("age", "mfgyear") if c in cols]
        if miss or len(has) != 1:
            raise ValueError(f"{self.path.name}: columns must be make, model, age (or mfg_year, not both), location, correction_factor; "
                             f"found {list(df.columns)}")
        by = "age" if has[0] == "age" else "mfg_year"
        table, rows, unmatched, errs, seen = {}, [], [], [], {}
        for line, r in enumerate(df.to_dict("records"), start=2):        # line 1 = header
            mk, md, wh, lc, cf = (str(r[cols[c]]).strip() for c in ("make", "model", has[0], "location", "correctionfactor"))
            if not any((mk, md, wh, lc, cf)):
                continue                                                  # empty line
            bad = []
            try:
                when = float(wh)
                assert when == int(when) and (when >= 0 if by == "age" else 1950 <= when <= 2100)
                when = int(when)
            except (ValueError, AssertionError):
                bad.append(f"{by} '{wh}' is not a whole {'number of years >= 0' if by == 'age' else 'year'}")
            try:
                a = float(cf.rstrip("%").strip())
                assert math.isfinite(a) and a > -100
            except (ValueError, AssertionError):
                bad.append(f"correction_factor '{cf}' is not a percent above -100")
            if self.loc_norm(lc) not in self.cities:
                bad.append(f"location '{lc}' is not one of {list(self.cities.values())}")
            if not mk or not md:
                bad.append("make and model are needed")
            if bad:
                errs.append(f"line {line}: " + "; ".join(bad))
                continue
            k = self.key(mk, md, lc, when)
            if k in seen:
                errs.append(f"line {line}: same make / model / location / {by} as line {seen[k]}")
                continue
            seen[k], table[k] = line, {"pct": a, "line": line}
            row = {"line": line, "make": mk, "model": md, by: when, "location": self.cities[self.loc_norm(lc)], "correction_pct": a}
            rows.append(row)
            if (_norm(mk), _norm(md)) not in self.known:
                unmatched.append(row)
        if errs:
            raise ValueError(f"{self.path.name}: " + " | ".join(errs[:20]) + (f" | ... {len(errs) - 20} more" if len(errs) > 20 else ""))
        return table, rows, unmatched, by

    def reload(self, strict=False) -> None:
        with self._lock:
            stamp = self._stamp()
            try:
                self.table, self.rows, self.unmatched, self.by = self._read()
                self.error, self.mtime, self.loaded_at = None, stamp, dt.datetime.now().isoformat(timespec="seconds")
                log.info("corrections: %d rows from %s%s", len(self.rows), self.path,
                         f" ({len(self.unmatched)} match no catalogue model)" if self.unmatched else "")
            except Exception as e:                                         # noqa: BLE001
                if strict:
                    raise
                self.error, self.mtime = f"{e} (the previous table, loaded {self.loaded_at}, is still used)", stamp
                log.error("corrections file not reloaded: %s", e)

    def current(self) -> "Corrections":
        """Re-read the file if it changed since the last read."""
        if self._stamp() != self.mtime:
            self.reload()
        return self

    def lookup(self, make, model_names, location, mfg_year, quote: dt.date) -> dict:
        """-> {pct, key, line, age, mfg_year}; pct 0 and key None when no row matches."""
        age = quote.year - int(mfg_year)
        when = age if self.by == "age" else int(mfg_year)
        for name in model_names:
            k = self.key(make, name, location, when)
            if k in self.table:
                return {**self.table[k], "key": k, "age": age, "mfg_year": int(mfg_year)}
        return {"pct": 0.0, "key": None, "line": None, "age": age, "mfg_year": int(mfg_year)}

    def info(self) -> dict:
        return {"file": str(self.path), "exists": self.path.exists(), "keyed_by": f"make + model + location + {self.by}",
                "age_rule": "age = quote year - mfg year (whole years)", "formula": "price = model price x (1 + correction_factor / 100)",
                "loaded_at": self.loaded_at, "rows": len(self.rows), "rows_matching_no_catalogue_model": self.unmatched,
                "error": self.error, "table": self.rows}


# ---------------------------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self):
        man = manifest()
        cfg = json.loads((MODEL_DIR / man["model_config"]).read_text(encoding="utf-8"))
        self.features, self.cats, self.y0 = list(cfg["F"]), list(cfg["cats"]), float(cfg["y0"])
        self.model = CatBoostRegressor()
        self.model.load_model(str(MODEL_DIR / man["model"]))
        assert list(self.model.feature_names_) == self.features, "model file and its config list different inputs"
        self.ranges = json.loads((MODEL_DIR / man["ranges"]).read_text(encoding="utf-8"))[man["ranges_key"]]
        mc = self.model.get_all_params().get("monotone_constraints") or {}
        mc = {self.model.feature_names_[int(k)]: v for k, v in mc.items()} if isinstance(mc, dict) else dict(zip(self.model.feature_names_, mc))
        self.mono = {k: int(v) for k, v in mc.items() if int(v)}
        self.day1 = Day1(json.loads(data_file("day1_rules").read_text(encoding="utf-8")))
        self._catalogue()
        self.train = pd.read_csv(data_file("training_data"), low_memory=False)      # the model's training bikes
        self.train_bikes = self.train["model_key"].value_counts()
        self.category_of = self.train.dropna(subset=["category"]).groupby("model_key")["category"].agg(lambda s: s.value_counts().index[0])
        self.cities = [c for c in self.train["city"].value_counts().index if c in CITIES] + \
                      [c for c in CITIES if c not in set(self.train["city"])]
        self.train["pass_type"] = [self.day1.pass_type(c, r) for c, r in zip(self.train["city"], self.train["rto"])]
        self.pass_bikes = self.train.groupby(["city", "pass_type"]).size()
        known = {(_norm(self.make_of[k]), _norm(n)) for k in self.make_of.index for n in self.model_names(k)}
        self.corrections = Corrections(corrections_file(), known, CITIES)

    def model_names(self, model_key) -> list[str]:
        """Names a correction row may use for this model: the catalogue name ('Classic 350'), the model part of model_key."""
        return [self.family[model_key], model_key.split("|", 1)[-1]]

    # ------------------------------------------------------------------ catalogue (same code as the notebook's data cell)
    def _catalogue(self):
        cat = pd.read_csv(data_file("catalogue"), low_memory=False)               # model_key precomputed at export
        pop = pd.read_csv(data_file("popularity"))
        num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
        year_of = lambda s: pd.to_datetime(s, errors="coerce", dayfirst=True).dt.year  # noqa: E731
        cat["ex_showroom"] = num(cat["ex_showroom"]); cat["engine_cc"] = num(cat["engine_cc"])
        cat["power_bhp"] = num(cat["mmv_power_bhp"]); cat["mileage_kmpl"] = num(cat["mmv_mileage"])
        cat["launch_year"] = year_of(cat["bmc_launch_date"]).fillna(cat["year_start"])
        cat["discontinued_year"] = year_of(cat["bmc_discontinued_date"]).fillna(cat["year_end"].where(cat["year_end"] < 9999))
        cat["is_discontinued"] = cat["status"].eq("Discontinued")
        c2 = cat[cat["status"] != "Upcoming"]
        M = c2.groupby("model_key").agg(m_exsh_min=("ex_showroom", "min"), m_exsh_median=("ex_showroom", "median"),
                                        m_exsh_max=("ex_showroom", "max"), m_cc=("engine_cc", "median"),
                                        m_power_bhp=("power_bhp", "median"), m_mileage_kmpl=("mileage_kmpl", "median"),
                                        m_first_year=("year_start", "min"), m_last_year=("year_end", "max"))
        M["m_on_sale"] = M["m_last_year"] >= 9999
        self.M = M
        self.P = pop.set_index("model_key")["popularity_class"]
        # years the web form offers a variant: launch .. discontinuation (on sale -> open) +- AVAIL_MARGIN, inside the window
        # resolve_variant accepts
        launch = np.minimum(c2["year_start"], c2["launch_year"])
        disc = np.maximum(c2["discontinued_year"].fillna(np.inf), c2["year_end"].where(c2["year_end"] < 9999, np.inf))
        c2 = c2.assign(avail_from=np.maximum(launch - AVAIL_MARGIN, c2["year_start"] - YEAR_TOL),
                       avail_to=np.minimum(disc + AVAIL_MARGIN, (c2["year_end"] + YEAR_TOL).where(c2["year_end"] < 9999, np.inf)))
        self.cat = c2.set_index("m2w_variant_id", drop=False)
        self.family = c2.groupby("model_key")["model_family"].agg(lambda s: s.value_counts().index[0])
        self.make_of = c2.groupby("model_key")["make"].agg(lambda s: s.value_counts().index[0])

    # ------------------------------------------------------------------ dropdown data
    def _available(self, year: int | None) -> pd.DataFrame:
        """Variants offered for this mfg year (all variants when year is None)."""
        c = self.cat
        return c if year is None else c[(c["avail_from"] <= year) & (c["avail_to"] >= year)]

    def mfg_years(self) -> list[int]:
        """Mfg years (newest first) with at least one variant on offer, from FIRST_YEAR to this year."""
        a = self.cat
        return [y for y in range(dt.date.today().year, FIRST_YEAR - 1, -1) if ((a["avail_from"] <= y) & (a["avail_to"] >= y)).any()]

    def makes(self, year: int | None = None) -> list[str]:
        keys = self._available(year)["model_key"].unique()
        return sorted(self.make_of[keys].unique(), key=str.lower)

    def models(self, make: str, year: int | None = None) -> list[dict]:
        keys = self.make_of[self.make_of == make].index
        if not len(keys):
            raise InputError(f"unknown make '{make}'")
        keys = keys.intersection(self._available(year)["model_key"].unique())
        out = [{"model_key": k, "model": self.family[k], "training_bikes": int(self.train_bikes.get(k, 0))} for k in keys]
        return sorted(out, key=lambda r: (-r["training_bikes"], r["model"].lower()))

    def variants(self, model_key: str, year: int | None = None) -> list[dict]:
        self._variant_rows(model_key, None)
        v = self._available(year)
        v = v[v["model_key"] == model_key].sort_values(["ex_showroom", "variant"], na_position="last")
        yr = lambda x: None if not np.isfinite(x) else int(x)  # noqa: E731
        return [{"variant_id": r.m2w_variant_id, "variant": r.variant, "year_start": int(r.year_start), "year_end": int(r.year_end),
                 "available_from": yr(r.avail_from), "available_to": yr(r.avail_to),
                 "ex_showroom": None if pd.isna(r.ex_showroom) else float(r.ex_showroom), "status": r.status} for r in v.itertuples()]

    def years(self, model_key: str | None = None, variant_id: str | None = None) -> list[int]:
        """Mfg years (newest first) the form offers: for a model / variant, else for the whole catalogue."""
        if model_key is None:
            return self.mfg_years()
        v = self._variant_rows(model_key, variant_id)
        return [y for y in self.mfg_years() if ((v["avail_from"] <= y) & (v["avail_to"] >= y)).any()]

    def _variant_rows(self, model_key, variant_id):
        v = self.cat[self.cat["model_key"] == model_key]
        if v.empty:
            raise InputError(f"unknown model '{model_key}'")
        if variant_id:
            v = v[v["m2w_variant_id"] == variant_id]
            if v.empty:
                raise InputError(f"variant '{variant_id}' is not a variant of '{model_key}'")
        return v

    def rto(self, registration: str | None, city: str) -> dict:
        """Registration passing of a bike in this city (what the model's passing inputs and the Day 1 sheet see)."""
        if city not in CITIES:
            raise InputError(f"city must be one of {self.cities}")
        m = self.day1.match(city, registration)
        pt = self.day1.pass_type(city, registration)
        return {"registration_rto": m["rto"] or None, "passing": m["passing"], "passing_type": pt, "passing_label": PASS_TXT[pt],
                "passing_inputs": {c: float(pt == c.removeprefix("pass_")) for c in PASS_COLS},
                "training_bikes_same_city_and_passing": int(self.pass_bikes.get((city, pt), 0)),
                "day1_sheet_row": {"sheet": m["sheet"], "rule": m["sheet_rule"], "applied": m["applied"],
                                   "amounts_by_band": dict(zip(self.day1.labels, m["amounts"])) if m["amounts"] else None}}

    # ------------------------------------------------------------------ features
    def resolve_variant(self, model_key, variant_id, mfg_year) -> tuple[pd.Series, str, list[str]]:
        """-> catalogue row, variant_basis, warnings. Unknown variant -> cheapest year-valid variant (training rule)."""
        warn = []
        if variant_id:
            r = self._variant_rows(model_key, variant_id).iloc[0]
            if not (r.year_start - YEAR_TOL <= mfg_year <= r.year_end + YEAR_TOL):
                raise InputError(f"mfg year {mfg_year} is outside the variant's catalogue years {int(r.year_start)}-"
                                 f"{'on sale' if r.year_end >= 9999 else int(r.year_end)} (±{YEAR_TOL})")
            if not (r.avail_from <= mfg_year <= r.avail_to):
                to = "on sale" if not np.isfinite(r.avail_to) else int(r.avail_to)
                warn.append(f"Mfg year {mfg_year} is outside the variant's launch - discontinuation years ({int(r.avail_from)}-{to}).")
            return r, "matched_variant", warn
        g = self._variant_rows(model_key, None)
        gy = g[(g["year_start"] - YEAR_TOL <= mfg_year) & (g["year_end"] + YEAR_TOL >= mfg_year)]
        if gy.empty:
            raise InputError(f"no variant of '{model_key}' is valid for mfg year {mfg_year}")
        r = gy.sort_values("ex_showroom", na_position="last").iloc[0]
        warn.append(f"Variant not given: the model's base variant for {mfg_year} is used ('{r.variant}'), as in training.")
        return r, "model_base_variant", warn

    def category(self, model_key, r) -> str:
        if model_key in self.category_of.index:
            return self.category_of[model_key]
        if str(r.fuel_type).lower() == "electric":
            return "EV"
        return "Scooter" if str(r.body_type).lower().startswith("scooter") else "Bike"

    @staticmethod
    def vehicle_age(mfg_year, quote: dt.date):
        """The training notebook's age (used for the odometer plausibility limits only)."""
        return quote.year + (quote.month - 1) / 12 - (np.asarray(mfg_year, float) + 0.5)

    @staticmethod
    def mfg_date(mfg_year, mfg_month) -> dt.date:
        """The manufacture date age_exact counts from: the 15th of the mfg month, 1 July when the month is not known."""
        known = mfg_month is not None and not (isinstance(mfg_month, float) and np.isnan(mfg_month))
        m, d = (int(mfg_month), 15) if known else NO_MONTH
        return dt.date(int(mfg_year), m, d)

    @classmethod
    def exact_age(cls, mfg_year, mfg_month, quote: dt.date) -> np.ndarray:
        """age_exact: years (365.25 days) from the manufacture date to the quote date, never below 0. mfg_month: one value
        for all years, or one per year (None / NaN = not known)."""
        years = np.atleast_1d(mfg_year)
        months = mfg_month if isinstance(mfg_month, (list, tuple, np.ndarray)) else [mfg_month] * len(years)
        days = [(quote - cls.mfg_date(y, m)).days for y, m in zip(years, months)]
        return np.clip(np.array(days, float) / 365.25, 0, None)

    @staticmethod
    def odometer(km, age) -> tuple[np.ndarray, np.ndarray]:
        """Training plausibility rules as limits: -> (km used, 'cap' code: 0 ok / 1 held at the minimum / 2 held at the maximum)."""
        age = np.asarray(age, float)
        km = np.full(age.shape, np.nan) if km is None else np.full(age.shape, float(km))
        hi = np.minimum(ODO_MAX, ODO_MAX_PER_YEAR * np.clip(age, 0.25, None))
        lo = np.where(age >= 1, ODO_MIN_PER_YEAR * age, 0.0)
        code = np.where(km > hi, 2, np.where(km < lo, 1, 0))
        return np.clip(km, lo, hi), code

    def feature_rows(self, model_key, r, basis, mfg_years, mfg_month, odometer_km, city, registration, quote: dt.date,
                     override=None) -> pd.DataFrame:
        """COR15A's 28 inputs for one bike at several mfg years (same variant row, city and registration; mfg_month one for all
        or one per year); override = {input: value} (self-test)."""
        m = self.M.loc[model_key]
        years = np.asarray(mfg_years, float)
        km, _ = self.odometer(odometer_km, self.vehicle_age(years, quote))
        pt = self.day1.pass_type(city, registration)
        disc = r.is_discontinued
        f = pd.DataFrame({
            "v_ex_showroom": r.ex_showroom, "m_exsh_median": m.m_exsh_median, "m_exsh_min": m.m_exsh_min, "m_exsh_max": m.m_exsh_max,
            "v_engine_cc": r.engine_cc if pd.notna(r.engine_cc) else m.m_cc,
            "v_power_bhp": r.power_bhp if pd.notna(r.power_bhp) else m.m_power_bhp,
            "v_mileage_kmpl": r.mileage_kmpl if pd.notna(r.mileage_kmpl) else m.m_mileage_kmpl,
            AGE: self.exact_age(years, mfg_month, quote), "odometer_km": km,
            "model_years_on_market": quote.year - m.m_first_year,
            "years_since_discontinued": max(quote.year - r.discontinued_year, 0) if disc else 0,
            "v_year_start": r.year_start, "make": r.make, "model_key": model_key, "m2w_model_id": r.m2w_model_id,
            "category": self.category(model_key, r), "v_segment": r.body_segment, "v_status": r.status,
            "m_on_sale": m.m_on_sale, "variant_basis": basis, "popularity_class": self.P.get(model_key, np.nan),
            **{col: float(city == c) for c, col in zip(CITIES, CITY_COLS)},
            **{col: float(pt == col.removeprefix("pass_")) for col in PASS_COLS}}, index=range(len(years)))
        for k, v in (override or {}).items():
            f[k] = v
        return f[self.features]

    def predict_rows(self, f: pd.DataFrame) -> np.ndarray:
        """The model's 1-owner price (₹, unrounded)."""
        x = f[self.features].copy()
        for c in self.cats:
            x[c] = x[c].map(lambda v: "missing" if pd.isna(v) else str(v)).astype(object)
        x = x.astype({c: float for c in self.features if c not in self.cats})
        return np.exp(self.model.predict(Pool(x, cat_features=self.cats)) + self.y0)

    @staticmethod
    def owner_mult(owner_count) -> float:
        return (1 - OWNER_CUT) ** (max(int(owner_count), 1) - 1)

    def model_price(self, f: pd.DataFrame, owner_count) -> np.ndarray:
        """COR15A's model price in whole rupees (1-owner price x 0.85^(owners - 1)), as the experiment's ORModel.predict."""
        return np.round(self.predict_rows(f) * self.owner_mult(owner_count))

    def half_width(self, age, level) -> np.ndarray:
        L = self.ranges["levels"][str(level)]
        w = L["log_half_width_by_age_band"]
        return np.array([next(w.get(name, L["log_half_width_fallback"]) for name, top in AGE_BANDS if a < top) for a in np.atleast_1d(age)])

    def training_reference(self, model_key, variant_id, basis, mfg_year, city) -> dict:
        """Median price actually paid for similar training bikes (any owners / passing / km)."""
        p = self.train
        want = {"mfg_year": float(mfg_year), "model_key": model_key, "variant_id": variant_id if basis == "matched_variant" else None,
                "city": city}
        for keys, min_n, label in TM_LEVELS:
            if "variant_id" in keys and want["variant_id"] is None:
                continue
            s = p
            for k in keys:
                s = s[s[k] == want[k]]
            if len(s) >= min_n:
                return {"median_price": float(s["price"].median()), "bikes": int(len(s)), "matched_on": label}
        return {"median_price": None, "bikes": 0, "matched_on": "no similar training bikes"}

    # ------------------------------------------------------------------ the full prediction
    def price(self, make, model_key, variant_id, mfg_year, owner_count, odometer_km, city, quote: dt.date | None = None,
              mfg_month: int | None = None, registration: str | None = None, hp_status: str = "cash") -> dict:
        quote = quote or dt.date.today()
        hp_status = str(hp_status or "cash").strip().lower()
        if hp_status not in HP_STATUSES:
            raise InputError(f"hp_status must be one of {list(HP_STATUSES)}, not '{hp_status}'")
        hp_full = hp_cut_of(hp_status)
        if self.make_of.get(model_key) != make:
            raise InputError(f"model '{model_key}' is not a model of make '{make}'")
        if city not in CITIES:
            raise InputError(f"city must be one of {self.cities}")
        if mfg_year > quote.year:
            raise InputError(f"mfg year {mfg_year} is after the quote year {quote.year}")
        if mfg_month is not None and not 1 <= mfg_month <= 12:
            raise InputError(f"mfg month must be 1-12, not {mfg_month}")
        if mfg_month and mfg_year == quote.year and mfg_month > quote.month:
            raise InputError(f"mfg month {mfg_year}-{mfg_month:02d} is after the quote date {quote.isoformat()}")
        registration = (registration or "").strip() or None
        r, basis, warn = self.resolve_variant(model_key, variant_id, mfg_year)
        # the same bike made at every manufacture date the API can be asked (the 15th of every month and 1 July, from the oldest
        # catalogue year to the quote year; dates after the quote date have age 0): the price at the asked date, and the range
        # made monotonic over age (the range width steps at the age-band edges; Low / High must never move against the
        # depreciation order, between years or months)
        yrs = np.arange(min(FIRST_YEAR, mfg_year), quote.year + 1)
        gy = np.r_[np.repeat(yrs, 12), yrs]
        gm = np.r_[np.tile(np.arange(1, 13, dtype=float), len(yrs)), np.full(len(yrs), np.nan)]
        i = int(np.where((gy == mfg_year) & ((gm == mfg_month) if mfg_month else np.isnan(gm)))[0][0])
        f = self.feature_rows(model_key, r, basis, gy, gm, odometer_km, city, registration, quote)
        one = self.predict_rows(f)
        model_price = np.round(one * self.owner_mult(owner_count))
        # correction factor (corrections.csv) on top of the model price: x = x + x * a / 100, a by make + model + location + age
        # (age = quote year - mfg year), the same for every grid point of a mfg year
        corr = self.corrections.current()
        names = self.model_names(model_key)
        cf = {int(y): corr.lookup(make, names, city, int(y), quote) for y in np.unique(gy)}
        pct = np.array([cf[int(y)]["pct"] for y in gy])
        mid = np.round(model_price * (1 + pct / 100))
        c = cf[int(mfg_year)]
        age = f[AGE].values
        rto = self.rto(registration, city)
        d1 = self.day1.cut(city, registration, mid[i])            # band of the corrected price
        cut_full = float(d1["cut"])
        cut, hp_cut, no_cut = cut_rule(float(mid[i]), cut_full, hp_full)   # the cuts taken (none below ₹10k / at ₹0 or below)
        old_first = np.argsort(-age, kind="stable")
        at = int(np.where(old_first == i)[0][0])
        ranges = {}
        for lv in self.ranges["levels"]:
            w = self.half_width(age, lv)
            lo, hi = (mid * np.exp(-w))[old_first], (mid * np.exp(w))[old_first]
            lo_env = np.minimum.accumulate(lo[::-1])[::-1]      # Low: never above the Low of a younger bike
            hi_env = np.maximum.accumulate(hi)                   # High: never below the High of an older bike
            ranges[lv] = {"low": round(float(lo_env[at] + cut + hp_cut), -2), "high": round(float(hi_env[at] + cut + hp_cut), -2),
                          "level_pct": int(lv),
                          "age_band": next(n for n, top in AGE_BANDS if age[i] < top)}

        # ---- notes
        if c["key"]:
            warn.append(f"Correction {c['pct']:+g}% applied to the model price (₹{model_price[i]:,.0f} → ₹{mid[i]:,.0f}): "
                        f"{make} {self.family[model_key]}, {city}, {corr.by.replace('_', ' ')} "
                        f"{c['age'] if corr.by == 'age' else c['mfg_year']} ({corr.path.name} line {c['line']}).")
        if corr.error:
            warn.append(f"Correction file not reloaded: {corr.error}")
        if mfg_month is None:
            warn.append(f"Mfg month not given: the age counts from 1 July {mfg_year} (mid-year), as in training for bikes without "
                        f"a Vahan month; give the month for a closer price.")
        km_used, code = self.odometer(odometer_km, self.vehicle_age([mfg_year], quote))
        if odometer_km is None:
            warn.append("Odometer not given: priced as 'unknown odometer' (as in training).")
        elif code[0]:
            warn.append(f"Odometer {odometer_km:,.0f} km is {'below' if code[0] == 1 else 'above'} what the training data treats as "
                        f"plausible for a bike made in {mfg_year}; priced at {km_used[0]:,.0f} km.")
        loc, pas, rc = Day1.loc(city), d1["passing"], d1["rto"]
        nb = rto["training_bikes_same_city_and_passing"]
        if registration is None:
            warn.append("Registration not given: priced as local passing (as in training); no Day 1 cut.")
        elif rto["passing_type"] == "unknown":
            warn.append(f"Registration '{registration}' not understood (expected a state + RTO code, e.g. MH12AB1234): priced as "
                        f"local passing; no Day 1 cut.")
        elif d1["sheet_rule"].startswith("Inter State"):
            what = ("no change (₹0 in the sheet)" if cut_full == 0 else
                    f"−₹{abs(cut_full):,.0f} in the sheet, not taken off (no-cut rule)" if cut != cut_full else
                    f"{'cut −' if cut_full < 0 else 'added +'}₹{abs(cut_full):,.0f}")
            warn.append(f"Day 1 Inter State rule: {what} (bike in {loc}, {pas} passing {rc}, band {d1['band']} of the "
                        f"{'corrected ' if c['key'] else ''}model price ₹{mid[i]:,.0f}). Few training bikes have other-state passing ({nb} in {city}), so the sheet amount sets "
                        f"this adjustment.")
        elif d1["sheet_rule"].startswith("Inter City") and pas != loc:
            warn.append(f"Inter City passing ({pas}, {rc}) for a bike in {loc}: the model's passing inputs price it, learned from "
                        f"{nb} past purchases; the Day 1 sheet's Inter City amount (−₹{abs(d1['sheet_amount']):,.0f}) is not taken "
                        f"off (day1.sheet_amount).")
        elif not d1["covered"]:
            warn.append(f"No Day 1 rule for {pas} passing ({rc}) of a bike in {loc}: no cut. The model's passing inputs price it "
                        f"({PASS_TXT[rto['passing_type']].lower()}; {nb} such training bikes in {city})"
                        + (" - check the price by hand." if nb < 20 else "."))
        n_train = int(self.train_bikes.get(model_key, 0))
        if n_train == 0:
            warn.append("Low confidence: this model has no bikes in the training data; the price leans on the catalogue features.")
        elif n_train < 10:
            warn.append(f"Low confidence: only {n_train} training bikes of this model.")

        pred = round(float(mid[i] + cut + hp_cut), -2)
        if no_cut:
            dropped = [f"{k} −₹{abs(v):,.0f}" for k, v in (("Day 1", cut_full), ("HP", hp_full)) if v < 0]
            what, verb = " and ".join(dropped), "is" if len(dropped) == 1 else "are"
            p = f"{'corrected ' if c['key'] else ''}model price ₹{round(float(mid[i]), -2):,.0f}"
            warn.append(f"No cuts taken (no-cut rule): the {p} is below ₹{NO_CUT_BELOW:,.0f}, so {what} {verb} not taken off."
                        if no_cut == "below_min_price" else
                        f"No cuts taken (no-cut rule): {what.replace(' and ', ' + ')} would bring the {p} to ₹0 or below, so "
                        f"{'it is' if len(dropped) == 1 else 'they are'} not taken off.")
        feats = f.iloc[i].to_dict()
        return {
            "model": MODEL_NAME, "quote_date": quote.isoformat(),
            "bike": {"make": make, "model": self.family[model_key], "model_key": model_key, "variant": r.variant,
                     "variant_id": r.m2w_variant_id, "variant_basis": basis, "mfg_year": int(mfg_year),
                     "mfg_month": None if mfg_month is None else int(mfg_month), "owner_count": int(owner_count),
                     "odometer_km_entered": odometer_km, "city": city, "registration_number": registration,
                     "registration_rto": rto["registration_rto"], "hp_status": hp_status,
                     "vehicle_type": "scooter" if str(r.body_type).lower().startswith("scooter") else "bike"},
            "predicted_price": pred,
            "price_band_5k": {"low": pred - BAND_INR, "high": pred + BAND_INR, "band_inr": BAND_INR},
            "model_range": ranges["90"], "model_ranges": ranges,
            "price_steps": {"one_owner_price": round(float(one[i]), -2), "owner_multiplier": round(self.owner_mult(owner_count), 6),
                            "model_price": round(float(model_price[i]), -2), "correction_pct": float(c["pct"]),
                            "corrected_price": round(float(mid[i]), -2), "day1_cut": cut, "hp_cut": hp_cut,
                            "predicted_price": pred},
            "correction": {"applied": c["key"] is not None, "correction_pct": float(c["pct"]),
                           "amount": float(mid[i] - model_price[i]), "make": make, "model": self.family[model_key], "location": city,
                           "age": c["age"], "mfg_year": c["mfg_year"], "keyed_by": corr.by, "key": c["key"],
                           "file_line": c["line"], "file": corr.path.name},
            "rto": rto,
            "day1": {"cut": cut, "cut_before_rule": cut_full, "rule": d1["rule"], "price_band": d1["band"],
                     "covered": bool(d1["covered"]), "sheet": d1["sheet"],
                     "sheet_amount": float(d1["sheet_amount"]), "sheet_rule": d1["sheet_rule"],
                     "applies": "Inter State rows of Day 1 Logic.xlsx; Inter City rows are learned by the model (sheet amount shown only)"},
            "hp": {"status": hp_status, "cut": hp_cut, "cut_before_rule": hp_full,
                   "rule": f"cash: no cut; financed (hypothecation on the RC): −₹{HP_FINANCED_CUT:,.0f}, after the Day 1 cut"},
            "cut_rule": {"cuts_dropped": no_cut is not None, "why": no_cut, "no_cut_below_inr": NO_CUT_BELOW,
                         "rule": f"the Day 1 and HP deductions are not taken when the corrected price is below ₹{NO_CUT_BELOW:,.0f}, "
                                 "or when they would bring the price to ₹0 or below (a Day 1 addition is kept)"},
            "training_reference": self.training_reference(model_key, r.m2w_variant_id, basis, mfg_year, city),
            "training_bikes_for_model": n_train,
            "features": {k: _num(v) for k, v in feats.items()},
            "monotonic_rules_in_model": self.mono,
            "warnings": warn,
        }


@lru_cache(maxsize=1)
def engine() -> Engine:
    return Engine()
