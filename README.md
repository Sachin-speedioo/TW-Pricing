# TW Retail Pricing API

Gives the procurement price of a used two-wheeler: a predicted price, a ±₹5,000 band, and the model's 80 / 90 / 95% price
range. Model: **COR15A** (CatBoost, trained 20 Nov 2026 on 5,484 Speedioo bikes + scraped listings) with the **Day 1 Logic.xlsx**
RTO rules on top, bundled in `model/` with the data it needs in `data/`. The folder is self-contained: clone it, install the
requirements and run.

COR15A = an exact age from the manufacturing month and the pickup date, city as 4 inputs, the registration passing as 3 inputs,
trained on 1-owner prices with a fixed 15% off per extra owner. On top of the model price come a **correction factor** by make +
model + location + age (`data/corrections.csv`, see **Correction factors**), the Day 1 sheet's **Inter State** amount (from the
registration number, `registration_number`), and **−₹3,000 for a financed bike** (`hp_status`: `cash` = no cut, `financed` =
hypothecation on the RC). Inter City passing is learned by the model; the sheet's Inter City amount is shown as a reference only.
Neither the Day 1 nor the HP deduction is taken when the price before them is below ₹10,000, or when they would bring the price
to ₹0 or below (**no-cut rule**, see **How a price is made**).

| | URL |
|---|---|
| Web form | http://127.0.0.1:8000/app |
| Interactive docs (Swagger, try requests with **Authorize**) | http://127.0.0.1:8000/docs |
| Reference docs (ReDoc) | http://127.0.0.1:8000/redoc |
| OpenAPI schema | http://127.0.0.1:8000/openapi.json |

## Run

```bash
git clone <repo-url> tw-pricing-api && cd tw-pricing-api
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python manage_users.py add admin                       # first user (asks for a password, min. 8 characters)
python selftest.py                                     # optional, ~3.5 min: checks the install reproduces the model
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Start-up takes about 10 s (it loads the model, the catalogue and the training data). `--host 127.0.0.1` accepts connections from
this computer only; `--host 0.0.0.0` opens it to the network (put it behind HTTPS before exposing it beyond a trusted network:
logins and tokens travel in the requests).

From the parent folder (when the folder is named `app`) the package form also works: `python -m uvicorn app.main:app`,
`python -m app.selftest`, `python -m app.manage_users ...`.

### Docker

```bash
cp .env.example .env                                   # set TWR_ADMIN_PASSWORD (first user, min. 8 characters)
docker compose up -d --build                           # builds the image, starts it on http://localhost:8000
docker compose exec pricing-api python selftest.py     # optional, ~3.5 min
```

Or without compose:

```bash
docker build -t tw-pricing-api .
docker run -d --name tw-pricing-api -p 8000:8000 -v twr-state:/state -e TWR_ADMIN_PASSWORD=<password> tw-pricing-api
```

- The image (`python:3.14-slim` + CatBoost and its scientific-Python dependencies) holds the code, model and data; it runs as a non-root user and
  has a health check on `/health`.
- Logins live in the `/state` volume (`twr-state`): they survive rebuilds and restarts, and are never baked into the image
  (`.dockerignore` keeps `users.json`, `.jwt_secret` and `.env` out). `TWR_ADMIN_PASSWORD` only creates the first user while
  the volume has no users; later it is ignored.
- Users: `docker compose exec pricing-api python manage_users.py add <name>` (or `passwd`, `remove`, `list`).
- Port: `HOST_PORT` in `.env` changes the port on the host; platforms that set `PORT` (Cloud Run, Render, ...) are followed
  inside the container.
- New model: update `model/` and `data/` (see **Updating the model**), then `docker compose up -d --build`.
- Put HTTPS in front (a reverse proxy or the platform's load balancer) before exposing it beyond a trusted network.

### Configuration

Nothing needs configuring: every path defaults to this folder. Environment variables override them (`settings.py`):

| Variable | Default | Use |
|---|---|---|
| `TWR_MODEL_DIR` | `model/` | the model folder (manifest + files) |
| `TWR_DATA_DIR` | `data/` | catalogue, popularity, training data, Day 1 rules |
| `TWR_STATE_DIR` | this folder | where `users.json` and `.jwt_secret` live (e.g. a persistent volume) |
| `TWR_JWT_SECRET` | `.jwt_secret` file | token signing secret |
| `TWR_TOKEN_MINUTES` | 480 | login lifetime |
| `TWR_CORRECTIONS_FILE` | `data/corrections.csv` | the correction factors CSV (e.g. `/state/corrections.csv` in a container, to edit it without rebuilding) |
| `TWR_HP_FINANCED_CUT` | 3000 | rupees taken off a financed bike (`hp_status` `financed`) |
| `TWR_NO_CUT_BELOW` | 10000 | no Day 1 / HP deduction when the corrected price is below this many rupees (no-cut rule) |
| `TWR_ADMIN_USER`, `TWR_ADMIN_PASSWORD` | `admin`, unset | create the first user at start-up when there are no users (servers / containers without a shell) |

### Folder

| Path | Content |
|---|---|
| `main.py` | FastAPI routes |
| `pipeline.py` | catalogue, dropdown data, model inputs, registration passing, Day 1 rules, price and ranges |
| `auth.py`, `manage_users.py` | login (password hashes, JWT), user admin |
| `settings.py` | paths and environment variables |
| `selftest.py` | the checks under **Check** |
| `static/index.html` | web form |
| `model/manifest.json` | names the model files, the range calibration, the ± band and the data files, with sha256s |
| `model/COR15A_all.cbm`, `.json` | the CatBoost model (517 trees) and its input list / log-price offset / owner cut, as trained |
| `model/ranges.json` | the 80 / 90 / 95% range widths by age band (calibrated on COR15A's unseen test set, 1,096 bikes) |
| `data/catalogue.csv` | the two-wheeler catalogue (5,278 variants, `model_key` precomputed) |
| `data/popularity.csv` | popularity class per model |
| `data/training_data.csv` | the model's 5,484 training bikes (inputs, registration RTO prefix only, price paid): training-bike counts, categories, passing counts, training-median reference |
| `data/day1_rules.json` | Day 1 Logic.xlsx as the API reads it: price bands, Inter State / Inter City rows, Mumbai / Pune RTO lists, assumed Bengaluru RTO list |
| `data/corrections.csv` | correction factors (%) by make + model + location + age, edited by the business; shipped empty (header only) |
| `data/selftest_eval.csv` | Evaluation Sheet 2 + Data Sheet 2 bikes (200) with COR15A's saved prices and Day 1 cuts (RTO prefix only, no personal data), for the self-test |
| `postman/` | Postman collection + environment: every endpoint, with tests and real example responses |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.env.example` | container build and run (see **Docker**) |
| `users.json`, `.jwt_secret` | created at first use; git-ignored, never commit them |

### Updating the model

The app serves whatever `model/manifest.json` describes. In the development project, `python scripts/export_app_bundle_cor15a.py`
rewrites `model/` and `data/` with COR15A and the current `Day 1 Logic.xlsx`. It checks the bikes, prices and test split against
the training run before it replaces anything. Then run `python selftest.py`, commit, and restart the server. A changed Day 1
sheet only needs this export; the model stays the same. The earlier Pure MAXFIT + Optuna bundle is in this repository's history
(commit `4f90aba`); this pipeline does not serve it.

## Login

Every `/api/*` and `/auth/me` call needs a token. Get one with the username and password (form fields, OAuth2 password flow):

```bash
curl -X POST http://127.0.0.1:8000/auth/token -d "username=admin&password=<password>"
```
```json
{"access_token": "eyJhbGciOiJIUzI1NiIs...", "token_type": "bearer", "expires_in": 28800}
```

Send it on each call as `Authorization: Bearer <access_token>`. Tokens last 8 hours (`TWR_TOKEN_MINUTES`); after that the API
answers `401` and you log in again.

Users (stored as salted PBKDF2-SHA256 hashes in `users.json`, never as plain text):

```bash
python manage_users.py list
python manage_users.py add <username>        # asks for the password (min. 8 characters), or --password
python manage_users.py passwd <username>
python manage_users.py remove <username>
```

Changes take effect at once, without a restart. Tokens are signed (HS256) with the secret in `.jwt_secret` (created on first
start) or the `TWR_JWT_SECRET` environment variable. Keep it private: anyone who has it can make valid tokens. Changing it
logs everyone out.

## Endpoints

| Method | Path | Login | Returns |
|---|---|---|---|
| GET | `/health` | no | `{"status": "ok", "model": ...}` |
| POST | `/auth/token` | no | token (above) |
| GET | `/auth/me` | yes | `{"username": "admin"}` |
| GET | `/api/years` | yes | mfg years, newest first |
| GET | `/api/makes?year=` | yes | makes |
| GET | `/api/models?make=&year=` | yes | models of a make |
| GET | `/api/variants?model_key=&year=` | yes | variants of a model |
| GET | `/api/cities` | yes | cities |
| GET | `/api/rto?city=&registration=` | yes | registration passing + the Day 1 sheet row for it |
| GET | `/api/day1-rules` | yes | the Day 1 Logic.xlsx rules the API uses |
| GET | `/api/corrections` | yes | the correction factors in use, load errors, rows that match no model |
| POST | `/api/predict` | yes | price, band, ranges, correction, passing, Day 1 cut |

The web form asks **Reg. No. → make → model → variant → mfg month → mfg year**: make, model and variant lists come without
`year` (the whole catalogue), then `/api/years?model_key=&variant_id=` offers only the years that model / variant was on sale.
With `year`, each list holds only what was on sale that year: from 1 year before a variant's launch to 1 year after its
discontinuation (on sale → this year). The form shows a fair-value range of ±₹5,000 for bikes and ±₹3,000 for scooters
(`bike.vehicle_type`); the API's `price_band_5k` stays ±₹5,000 for every vehicle.

### GET /api/years

Optional `model_key` and `variant_id` limit the list to that model / variant's years.

```bash
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/years
```
```json
[2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, "...", 1990]
```

`/api/years?model_key=royalenfield|classic 350` → `[2026, 2025, ..., 2008]`

### GET /api/makes?year=2022

```json
["22Kymco", "22Motors", "Aahana", "ABZO", "...", "Yamaha", "Yezdi"]
```
(175 makes for 2022.)

### GET /api/models?make=Royal Enfield&year=2022

Sorted by the number of training bikes, then name. `training_bikes` = bikes of this model in the training data; `0` means the
model was never bought and the price leans on the catalogue features (the response then carries a low-confidence warning).

```json
[
  {"model_key": "royalenfield|classic 350", "model": "Classic 350", "training_bikes": 634},
  {"model_key": "royalenfield|hunter 350", "model": "Hunter 350", "training_bikes": 155},
  {"model_key": "royalenfield|bullet 350", "model": "Bullet 350", "training_bikes": 123}
]
```

Use `model_key` (not the name) in later calls. URL-encode it: `royalenfield%7Cclassic%20350`.

### GET /api/variants?model_key=royalenfield|classic 350&year=2022

Cheapest first. `year_start` / `year_end` = the catalogue's years (`9999` = on sale); `available_from` / `available_to` = the
years the form offers it (`null` = on sale).

```json
[
  {"variant_id": "BW-V136", "variant": "Standard", "year_start": 2009, "year_end": 2021, "available_from": 2008,
   "available_to": 2022, "ex_showroom": 138644.0, "status": "Discontinued"}
]
```

### GET /api/cities

```json
["Pune", "Mumbai", "Bangalore", "Delhi"]
```

The cities the model knows (one 0/1 input each); `/api/predict` accepts only these.

### GET /api/rto?city=Pune&registration=MH04AB1234

How a registration is read for a bike in that city. Only the state + RTO code is read (`MH 4`). Passing types:

- `local`
- `other_metro`: Mumbai ↔ Pune
- `rest_of_state`: Maharashtra outside Mumbai / Pune, Karnataka outside Bengaluru
- `other_state`
- `unknown`: no registration, or one that can't be read; priced as local

`day1_sheet_row.applied` says whether that row's amount is taken off the price.

```json
{"registration_rto": "MH 4", "passing": "Mumbai", "passing_type": "other_metro",
 "passing_label": "Other big city, same state (Mumbai <-> Pune)",
 "passing_inputs": {"pass_other_metro": 1.0, "pass_rest_of_state": 0.0, "pass_other_state": 0.0},
 "training_bikes_same_city_and_passing": 76,
 "day1_sheet_row": {"sheet": "Inter City", "rule": "Inter City: bike in Pune, MH 4 passing", "applied": false,
                    "amounts_by_band": {"Up to ₹75k": -10000.0, "₹75k – ₹1.1L": -20000.0, "...": "..."}}}
```

### GET /api/day1-rules

The sheet as the API reads it:

- `bands_upper_inr`: 75k, 1.1L, 1.6L, 2.5L, 5L (above 5L is the last band), with `band_labels`
- every row: `sheet`, `location`, `passing`, `cells`, `amounts` per band, `applied`
- `mumbai_rto` / `pune_rto`: from the sheet
- `bengaluru_rto`: assumed (KA 01–05, 41, 43, 50–53, 57, 59–61)
- reading notes: `'-25l'` is read as −₹25k

### POST /api/predict

Request (JSON):

| Field | Type | Required | Notes |
|---|---|---|---|
| `make` | string | yes | from `/api/makes` |
| `model_key` | string | yes | from `/api/models`; must belong to `make` |
| `variant_id` | string / null | no | from `/api/variants`; null = not known → the model's cheapest variant for that year is used (as in training) |
| `mfg_year` | int | yes | 1980 – quote year; must be within the variant's catalogue years ± 3 |
| `mfg_month` | int / null | no | 1 – 12, the manufacturing month (RC / Vahan `MM/YYYY`); null = not known → the age counts from 1 July (as in training) |
| `owner_count` | int | no (default 1) | 1 – 4; 4 = 4 or more; 15% off per extra owner |
| `odometer_km` | number | yes | 0 – 2,000,000 |
| `city` | string | yes | from `/api/cities`: where the bike is bought |
| `registration_number` | string / null | no | e.g. `MH12AB1234`; only the state + RTO code is read (passing); null = local passing, no Day 1 cut |
| `hp_status` | `"cash"` / `"financed"` | no (default `cash`) | how the bike was bought: `cash` = no cut; `financed` (on a loan, hypothecation / HP on the RC) = −₹3,000 (not taken under the no-cut rule). Case is ignored; null or blank = `cash`; anything else → 422 |
| `quote_date` | date | no (default today) | `YYYY-MM-DD`: the pickup / quote date; the bike's age is counted to it |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"make": "Royal Enfield", "model_key": "royalenfield|classic 350", "variant_id": "BW-V136", "mfg_year": 2020,
       "mfg_month": 8, "owner_count": 1, "odometer_km": 18000, "city": "Bangalore", "registration_number": "MH02AB1234",
       "hp_status": "cash", "quote_date": "2026-11-26"}'
```

Response (shortened; `features` lists all 28 model inputs). This is a Bengaluru bike with a Mumbai registration, so the Day 1
Inter State amount for the band of the model price (₹1.1L – ₹1.6L) is taken off. With `"hp_status": "financed"` every price
below (predicted price, band, ranges) is ₹3,000 lower and `price_steps.hp_cut` is −3000; the Day 1 band does not change (a
cheap bike may instead get no cuts at all: see the no-cut rule):

```json
{
  "model": "COR15A",
  "quote_date": "2026-11-26",
  "bike": {"make": "Royal Enfield", "model": "Classic 350", "model_key": "royalenfield|classic 350", "variant": "Standard",
           "variant_id": "BW-V136", "variant_basis": "matched_variant", "mfg_year": 2020, "mfg_month": 8, "owner_count": 1,
           "odometer_km_entered": 18000.0, "city": "Bangalore", "registration_number": "MH02AB1234",
           "registration_rto": "MH 2", "hp_status": "cash", "vehicle_type": "bike"},
  "predicted_price": 95500.0,
  "price_band_5k": {"low": 90500.0, "high": 100500.0, "band_inr": 5000},
  "model_range": {"low": 57200.0, "high": 148900.0, "level_pct": 90, "age_band": "6-9 yrs"},
  "model_ranges": {
    "80": {"low": 66900.0, "high": 131900.0, "level_pct": 80, "age_band": "6-9 yrs"},
    "90": {"low": 57200.0, "high": 148900.0, "level_pct": 90, "age_band": "6-9 yrs"},
    "95": {"low": 49400.0, "high": 165400.0, "level_pct": 95, "age_band": "6-9 yrs"}
  },
  "price_steps": {"one_owner_price": 135500.0, "owner_multiplier": 1.0, "model_price": 135500.0, "correction_pct": 0.0,
                  "corrected_price": 135500.0, "day1_cut": -40000.0, "hp_cut": 0.0, "predicted_price": 95500.0},
  "rto": {"registration_rto": "MH 2", "passing": "Mumbai", "passing_type": "other_state", "passing_label": "Other state",
          "passing_inputs": {"pass_other_metro": 0.0, "pass_rest_of_state": 0.0, "pass_other_state": 1.0},
          "training_bikes_same_city_and_passing": 0,
          "day1_sheet_row": {"sheet": "Inter State", "rule": "Inter State: bike in Bengaluru, Mumbai passing", "applied": true,
                             "amounts_by_band": {"Up to ₹75k": -20000.0, "...": "..."}}},
  "day1": {"cut": -40000.0, "cut_before_rule": -40000.0, "rule": "Inter State: bike in Bengaluru, Mumbai passing",
           "price_band": "₹1.1L – ₹1.6L", "covered": true, "sheet": "Inter State", "sheet_amount": -40000.0,
           "sheet_rule": "Inter State: bike in Bengaluru, Mumbai passing", "applies": "..."},
  "hp": {"status": "cash", "cut": 0.0, "cut_before_rule": 0.0,
         "rule": "cash: no cut; financed (hypothecation on the RC): −₹3,000, after the Day 1 cut"},
  "cut_rule": {"cuts_dropped": false, "why": null, "no_cut_below_inr": 10000.0, "rule": "..."},
  "training_reference": {"median_price": 135076.0, "bikes": 57, "matched_on": "year + model"},
  "training_bikes_for_model": 652,
  "features": {"v_ex_showroom": 138644.0, "age_exact": 6.28, "odometer_km": 18000.0, "city_bangalore": 1.0,
               "pass_other_state": 1.0, "...": "..."},
  "monotonic_rules_in_model": {"odometer_km": -1, "m_exsh_median": 1, "age_exact": -1, "v_ex_showroom": 1},
  "warnings": ["Day 1 Inter State rule: cut −₹40,000 (bike in Bengaluru, Mumbai passing MH 2, band ₹1.1L – ₹1.6L of the model price ₹135,533). ..."]
}
```

The same bike in Pune with its own `MH12…` registration gets `predicted_price` 132,800, `day1.cut` 0 and `day1.rule`
"local passing (MH 12)".

| Field | Meaning |
|---|---|
| `predicted_price` | model price × (1 + correction % / 100) + Day 1 cut + HP cut (the cuts taken: none under the no-cut rule), rounded to ₹100; never ₹0 or below |
| `price_band_5k` | predicted price ± ₹5,000 (the web form uses ± ₹3,000 for scooters) |
| `bike.vehicle_type` | `scooter` or `bike`, from the catalogue's body type |
| `model_range` | the 90% range: about 9 in 10 real prices of such bikes fall inside (calibrated on COR15A's unseen test set, by age band); the Day 1 and HP cuts are added to it like to the price |
| `model_ranges` | the 80 / 90 / 95% ranges |
| `price_steps` | 1-owner price from the model → × 0.85 per extra owner = model price → × (1 + `correction_pct` / 100) = `corrected_price` → + Day 1 cut → + HP cut (`hp_cut`: 0 cash, −3,000 financed) = predicted price. `day1_cut` / `hp_cut` are the cuts taken (0 when the no-cut rule drops them) |
| `hp` | `status` (`cash` / `financed`), the `cut` taken off, `cut_before_rule` (−3,000 for financed even when the no-cut rule drops it), and the rule |
| `cut_rule` | the no-cut rule: `cuts_dropped` (true = no Day 1 / HP deduction taken), `why` (`below_min_price`: corrected price below `no_cut_below_inr`; `zero_or_below`: the cuts would bring the price to ₹0 or below; null), `no_cut_below_inr` |
| `correction` | the correction row used: `applied`, `correction_pct`, `amount` (₹), make / model / location / age (or mfg year), `file_line`; `applied` false and 0% when no row matches |
| `rto` | how the registration was read: RTO code, passing city / group, passing type, the model's 3 passing inputs, training bikes with that passing in that city, and the Day 1 sheet row |
| `day1` | the Day 1 rule used, the band of the model price, and the `cut` taken off (Inter State rows only; 0 when the no-cut rule drops it, the sheet's cut is then in `cut_before_rule`). `sheet_amount` / `sheet_rule` say what the sheet gives for any row; Inter City amounts are shown here but not taken off |
| `training_reference` | median price actually paid for similar training bikes (any owners / passing / km), matched on the most specific of: year + model + variant + city, year + model + variant, year + model (≥ 3 bikes; else 1–2 bikes) |
| `features` | the 28 values the model received |
| `monotonic_rules_in_model` | 1 = price never falls when the input rises; −1 = never rises |
| `warnings` | plain-text notes, below |

Warnings:
- Variant not given: the model's base variant for the year was used.
- Mfg year outside the variant's launch – discontinuation years (still priced when within its catalogue years ± 3).
- Mfg month not given: the age counts from 1 July of the mfg year.
- Odometer outside what the training data treats as plausible (> 150,000 km, > 40,000 km/yr, or < 300 km/yr at age ≥ 1):
  priced at the nearest plausible value, so more km never gives a higher price.
- Registration not given or not understood: priced as local passing, no Day 1 cut.
- Day 1 Inter State rule applied: the amount, the band, and how few training bikes have other-state passing.
- Inter City passing: priced by the model's passing inputs; the sheet's Inter City amount is not taken off.
- No Day 1 rule for this passing (e.g. a Gujarat registration, or rest of Maharashtra for a Bengaluru bike): no cut.
- Low confidence: the model has no training bikes, or fewer than 10.
- Correction applied: the %, the model price before and after, and the file line.
- Correction file not reloaded: a changed file had errors; the previous table is still used (details in `/api/corrections`).
- No cuts taken (no-cut rule): the corrected price is below ₹10,000, or the Day 1 + HP cuts would bring it to ₹0 or below;
  the warning names the cuts not taken off.

## Correction factors

`data/corrections.csv` (or the file `TWR_CORRECTIONS_FILE` names) adjusts the model price by a percentage per make + model +
location + age:

```
make,model,age,location,correction_factor
Royal Enfield,Classic 350,6,Pune,10
Royal Enfield,Classic 350,6,Bangalore,-5
Honda,Activa 6G,3,Mumbai,2.5
```

`x = x + x × a / 100`, with `x` the model price (after the owner cut) and `a` = `correction_factor`. In the example, a 2020
Classic 350 priced in Pune in 2026 (age 6) gets +10%: model price ₹1,32,826 → ₹1,46,109.

- **age** = quote year − mfg year, in whole years. The request gives `mfg_year`; the API works out the age. A 2020 bike quoted
  in 2026 is age 6. Rows may use a `mfg_year` column instead of `age` (one or the other, not both); then the key is the mfg
  year itself.
- **make / model**: the catalogue names (`/api/makes`, the `model` of `/api/models`) or the model part of `model_key`. Case,
  spaces and punctuation are ignored (`ROYAL ENFIELD` / `classic-350` match).
- **location**: one of `/api/cities`; `Bengaluru` is read as Bangalore.
- **correction_factor**: percent, `5` = +5%, `-3` = −3%; `5%` is also read. Must be above −100.
- The table is kept as a dict `{make|model|location|age: a}`. A bike whose key has no row gets no correction. Header names
  ignore case, spaces and `_` (`Correction Factor` works).
- **Changes apply without a restart**: the file is re-read when it changes. A file with an error (a non-number, an unknown
  location, the same key twice, a missing column) is refused as a whole. At start-up the API then does not start; later the
  previous table stays in use, and the error shows in `/api/corrections` and in each price's warnings.
- Rows whose make / model is not in the catalogue never apply; `/api/corrections` lists them and the self-test fails on them.
- Order with the other steps: the correction is applied to the model price. The Day 1 band is then picked from the corrected
  price, and the range is scaled the same way.
- The factors are business choices; the API does not stop them from pricing an older bike above a newer one (e.g. +10% at
  age 6 and −8% at age 5). The self-test reports such cases for the file in use.
- In a container the file is baked into the image. To edit it without rebuilding, put it in the `/state` volume and set
  `TWR_CORRECTIONS_FILE=/state/corrections.csv`.
- `scripts/export_app_bundle_cor15a.py` never replaces this file.

## Errors

| Code | When | Body |
|---|---|---|
| 401 | no / expired / bad token; wrong login | `{"detail": "Not authenticated"}` or `"Not logged in or session expired"` |
| 422 | invalid input: unknown make / model / variant, variant of another model, year outside the variant's years, mfg month after the quote date, city not in the list, `hp_status` other than cash / financed, missing field (e.g. `odometer_km`) | `{"detail": "unknown make 'Nope'"}` or FastAPI's field list |

## How a price is made

1. **Variant**: the chosen catalogue variant, or (not known) the model's cheapest variant sold in that year ± 3, as in training.
2. **Inputs** (28) are built exactly as in training (the training notebook's catalogue inputs + `scripts/cor15a_age.py`), from
   `data/catalogue.csv`, `data/popularity.csv` and the form:
   - variant / model: ex-showroom (variant; model median / min / max), cc, power, mileage, segment, status, launch year, on-sale
     flag, years on the market, years since discontinued. Missing cc / power / mileage → the model's median; category → the
     model's usual category in training (else EV / Scooter / Bike); popularity → the model's scraped-listing class.
   - `age_exact` = (quote date − manufacture date) / 365.25 days, never below 0. Manufacture date = the 15th of the mfg month,
     or 1 July when the month is not given. The request's `mfg_year` (required) reaches the model this way, not as a
     separate model input.
   - odometer: implausible readings are held at the nearest plausible value.
   - city: `city_mumbai`, `city_pune`, `city_bangalore`, `city_delhi` (0/1).
   - passing: `pass_other_metro`, `pass_rest_of_state`, `pass_other_state` (0/1), from the registration's state + RTO code
     against the bike's city:
     - MH RTOs listed under Mumbai / Pune in the Day 1 sheet → Mumbai / Pune passing; other MH → rest of Maharashtra
     - KA Bengaluru RTOs (assumed list) → Bengaluru; other KA → rest of Karnataka
     - DL → Delhi; any other state → other state
     - local passing or no registration → all 0
3. **Model price** = the CatBoost 1-owner price × 0.85^(owners − 1). The model has monotonic rules: an older bike or more km
   never gets a higher price. Owners act only through the fixed 15% cut.
4. **Correction**: model price × (1 + a / 100), with `a` from `data/corrections.csv` for make + model + location + age (age =
   quote year − mfg year); no row → unchanged. See **Correction factors**.
5. **Day 1 cut** (Day 1 Logic.xlsx): the band of the corrected price picks the amount from the row for bike city × passing. Bands:
   up to ₹75k, ₹75k – ₹1.1L, ₹1.1L – ₹1.6L, ₹1.6L – ₹2.5L, ₹2.5L – ₹5L, above ₹5L; a price exactly on a band's upper end is
   in that band.
   - Only **Inter State** rows are taken off. Delhi bikes with Pune / Bengaluru passing get the sheet's + amounts added.
   - Inter City rows (Pune / Mumbai bikes with other Maharashtra passing) are not taken off: the model learned that passing
     from past purchases. Their amount is shown in `day1.sheet_amount`.
   - Passing with no row in the sheet: no cut.
6. **HP cut**: `hp_status` `financed` (bike bought on a loan, hypothecation on the RC) → −₹3,000 (`TWR_HP_FINANCED_CUT`, ₹5,000 until 3 Dec 2026);
   `cash` → none. A flat amount after the Day 1 cut; the Day 1 band is still picked from the corrected price.
7. **No-cut rule** (3 Dec 2026): the Day 1 and HP deductions are not taken at all (neither of them) when
   - the corrected price, to ₹100 as shown, is below ₹10,000 (`TWR_NO_CUT_BELOW`), or
   - taking them would bring the price, to ₹100, to ₹0 or below.

   Only deductions are dropped; a Day 1 addition (Delhi bike, Pune / Bengaluru passing) is always kept. So the price is never
   ₹0 or below, and a bike under ₹10,000 is never cut.
8. **Ranges**: corrected price × exp(∓ width), width per age band of `age_exact`. Low and High are made monotonic over age
   (every mfg month and year), so the range never moves against the depreciation order. Then the Day 1 and HP cuts the price
   takes are added like to the price.

Known effect of the Day 1 sheet: its amounts step by price band. For Inter State passing, a newer bike whose model price just
crosses into the next band can end up a little below an older one. In the self-test this happens on 27 of 492 mfg-year steps
(22 at band edges, 5 more from the no-cut rule below);
e.g. a Classic 350 in Bengaluru with MH 02 passing: 2017 ₹76,900, 2018 ₹76,200. Local, Inter City and unregistered bikes are
not affected.

Known effect of the no-cut rule: because it drops all the cuts at once, more cuts can give a higher price. A 2012 Activa 3G in
Pune with KA 01 passing (corrected price ₹11,100): bought in cash, the Day 1 −₹10,000 is taken → ₹1,100; financed, Day 1 +
HP = −₹13,000 would go below ₹0, so nothing is taken → ₹11,100. Likewise a ₹10,100 bike cut to ₹100 sits below a ₹9,900 bike
that is not cut.

## Check

```bash
python selftest.py
```

Uses only the files in this folder, so it also checks a fresh clone / server (~3.5 min). Checks 1–5 run without correction
factors; check 6 covers them. It checks that the API:

1. rebuilds the 28 inputs of all 5,484 training bikes identically and gives the trained model's price;
2. reproduces COR15A's saved model price, passing, Day 1 rule, Day 1 cut and final price for the 200 Evaluation Sheet 2 / Data
   Sheet 2 bikes;
3. reaches every row of the Day 1 sheet in every band with the sheet's amount (Inter State applied, Inter City shown only);
4. never breaks the depreciation order (km, owners, mfg year, mfg month) for the price, Low, High or the ±₹5k band;
5. can price every year / model / variant the form offers;
6. loads the correction file in use (and every row names a catalogue model), and on a test file applies `x × (1 + a / 100)`
   for the right key, leaves bikes without a row unchanged, re-reads a changed file, refuses a broken one and reads `mfg_year`
   files. It reports, but does not fail on, cases where the factors in use put an older bike above a newer one;
7. prices cash and financed bikes (local, Inter City, Inter State, no registration, and cheap 4-owner bikes of the oldest
   year): the Day 1 band and sheet cut do not depend on the HP status; the price, Low, High and ±₹5k band take the Day 1 +
   HP (−₹3,000) cuts unless the no-cut rule drops them, checked against the rule written out in the test and at its edges;
   no price is ₹0 or below; every branch of the rule (cuts taken, below ₹10k, ₹0 or below, Day 1 addition kept) is reached;
   only `cash` / `financed` are accepted (any case; blank = cash).

Last run (2026-12-03): all 7 passed. The Postman collection (`postman/`) runs every endpoint with tests (28 requests, rebuilt
2026-12-03 with the no-cut rule; its saved examples are real responses, and its 86 test assertions pass on them). Last Newman
run against a server: 2026-11-26 (24 requests, 60 assertions, 0 failures), before the HP and no-cut requests were added.
