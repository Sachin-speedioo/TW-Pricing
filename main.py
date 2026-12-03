"""TW Retail pricing API (FastAPI) - the COR15A model + the Day 1 Logic.xlsx RTO rules behind a login.

Run (inside this folder):  python -m uvicorn main:app --host 127.0.0.1 --port 8000
    (from its parent:      python -m uvicorn app.main:app ...)
Web:   http://127.0.0.1:8000/app        (login, dropdowns, price)
Docs:  http://127.0.0.1:8000/docs       (Swagger; 'Authorize' with a username / password)
Users: python manage_users.py add <username>
Check: python selftest.py               (inputs = training, prices + Day 1 cuts = the saved COR15A run, depreciation rules hold)

Endpoints (all /api/* need 'Authorization: Bearer <token>' from POST /auth/token):
  POST /auth/token   form username + password -> JWT          GET /auth/me
  GET  /api/years | /api/makes?year= | /api/models?make=&year= | /api/variants?model_key=&year= | /api/cities
       (mfg year first: makes / models / variants on offer that year, by launch and discontinuation year)
  GET  /api/rto?registration=&city=   registration passing of a bike in that city (model inputs + Day 1 sheet row)
  GET  /api/day1-rules                the Day 1 Logic.xlsx rules the API uses (Inter State rows applied)
  GET  /api/corrections               the correction factors in use (data/corrections.csv)
  POST /api/predict  bike -> predicted price (model price x (1 + correction %) + Day 1 Inter State cut + HP cut), +-Rs 5k band,
                     the 80 / 90 / 95% range, passing, Day 1 rule, correction, HP status, training reference, the model's inputs
                     (registration_number -> RTO passing + Day 1 rule; hp_status 'cash' -> no cut, 'financed' -> -Rs 3,000;
                     no Day 1 / HP deduction when the price is below Rs 10,000 or the cuts would bring it to Rs 0 or below)
"""
from __future__ import annotations

import datetime as dt
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field, field_validator

from auth import USERS_FILE, authenticate, bootstrap_admin, create_token, current_user, load_users
from pipeline import BAND_INR, MODEL_NAME, InputError, engine
from settings import APP_DIR, HP_FINANCED_CUT, MODEL_DIR, NO_CUT_BELOW, manifest

STATIC = APP_DIR / "static"
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_):
    engine()                      # load the model, catalogue and Day 1 rules once at start-up
    user = bootstrap_admin()
    if user:
        log.info("created the first user '%s' (TWR_ADMIN_PASSWORD)", user)
    if not load_users():
        log.warning("no users in %s - add one: python manage_users.py add <name>", USERS_FILE)
    log.info("model '%s' from %s (exported %s)", MODEL_NAME, MODEL_DIR, manifest().get("exported"))
    yield


app = FastAPI(title="TW Retail pricing API", version="2.2.0", lifespan=lifespan,
              description=f"Procurement price for a used two-wheeler. Model: {MODEL_NAME} (+ correction factors, Day 1 Logic.xlsx "
                          f"Inter State cut from the registration number, −₹{HP_FINANCED_CUT:,.0f} for a financed bike; neither "
                          f"cut is taken when the price is below ₹{NO_CUT_BELOW:,.0f} or the cuts would bring it to ₹0 or below). "
                          "Log in via **Authorize** first.")


class Bike(BaseModel):
    make: str = Field(examples=["Royal Enfield"])
    model_key: str = Field(description="from /api/models", examples=["royalenfield|classic 350"])
    variant_id: str | None = Field(None, description="from /api/variants; empty = not known (the model's base variant is used)",
                                   examples=["BW-V136"])
    mfg_year: int = Field(ge=1980, le=2100, description="manufacturing year: the bike's age (model input age_exact, and the "
                          "correction factor's age = quote year - mfg year) is counted from it", examples=[2021])
    mfg_month: int | None = Field(None, ge=1, le=12, description="manufacturing month (Vahan / RC 'MM/YYYY'); empty = not known "
                                  "(the age counts from 1 July, as in training)", examples=[8])
    owner_count: int = Field(1, ge=1, le=4, description="4 = 4 or more; each extra owner takes 15% off")
    odometer_km: float = Field(ge=0, le=2_000_000, examples=[11249])
    city: str = Field(description="from /api/cities: where the bike is bought", examples=["Pune"])
    registration_number: str | None = Field(None, max_length=20, description="e.g. MH12AB1234; only the state + RTO code is used "
                                            "(registration passing). Empty = priced as local passing, no Day 1 cut",
                                            examples=["MH12AB1234"])
    hp_status: Literal["cash", "financed"] = Field("cash", description="how the bike was bought: 'cash' = no cut; 'financed' (on a "
                                                   f"loan, hypothecation / HP on the RC) = −₹{HP_FINANCED_CUT:,.0f} off the price "
                                                   "(case ignored)", examples=["cash"])
    quote_date: dt.date | None = Field(None, description="pickup / quote date: the bike's age is counted to it (default today)")

    @field_validator("hp_status", mode="before")
    @classmethod
    def _hp_lower(cls, v):
        return "cash" if v is None or (isinstance(v, str) and not v.strip()) else v.strip().lower() if isinstance(v, str) else v


def _call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except InputError as e:
        raise HTTPException(422, str(e))


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app")


@app.get("/app", include_in_schema=False)
def web_app():
    return FileResponse(STATIC / "index.html")


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok", "model": MODEL_NAME, "model_exported": manifest().get("exported"), "price_band_inr": BAND_INR,
            "hp_financed_cut_inr": HP_FINANCED_CUT, "no_cut_below_inr": NO_CUT_BELOW}


@app.post("/auth/token", tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends()):
    if not authenticate(form.username, form.password):
        raise HTTPException(401, "Wrong username or password", headers={"WWW-Authenticate": "Bearer"})
    token, ttl = create_token(form.username)
    return {"access_token": token, "token_type": "bearer", "expires_in": ttl}


@app.get("/auth/me", tags=["auth"])
def me(user: str = Depends(current_user)):
    return {"username": user}


YEAR = Query(None, ge=1980, le=2100, description="mfg year: only what was on sale that year (launch .. discontinuation)")


@app.get("/api/years", tags=["catalogue"])
def years(model_key: str | None = Query(None), variant_id: str | None = Query(None), _: str = Depends(current_user)):
    return _call(engine().years, model_key or None, variant_id or None)


@app.get("/api/makes", tags=["catalogue"])
def makes(year: int | None = YEAR, _: str = Depends(current_user)):
    return engine().makes(year)


@app.get("/api/models", tags=["catalogue"])
def models(make: str = Query(...), year: int | None = YEAR, _: str = Depends(current_user)):
    return _call(engine().models, make, year)


@app.get("/api/variants", tags=["catalogue"])
def variants(model_key: str = Query(...), year: int | None = YEAR, _: str = Depends(current_user)):
    return _call(engine().variants, model_key, year)


@app.get("/api/cities", tags=["catalogue"])
def cities(_: str = Depends(current_user)):
    return engine().cities


@app.get("/api/rto", tags=["rto"])
def rto(city: str = Query(..., description="from /api/cities"),
        registration: str | None = Query(None, max_length=20, description="e.g. MH12AB1234 (only the state + RTO code is read)"),
        _: str = Depends(current_user)):
    """The registration passing of a bike in this city: the model's three passing inputs and the Day 1 sheet row for it, with its
    amount per price band (applied = taken off the price: Inter State rows only; the band comes from the model price, see
    /api/predict)."""
    return _call(engine().rto, registration, city)


@app.get("/api/day1-rules", tags=["rto"])
def day1_rules(_: str = Depends(current_user)):
    """Day 1 Logic.xlsx as the API reads it: price bands, Inter State and Inter City rows (applied = taken off the price),
    Mumbai / Pune RTO lists of the sheet, the assumed Bengaluru RTO list."""
    return engine().day1.table()


@app.get("/api/corrections", tags=["price"])
def corrections(_: str = Depends(current_user)):
    """The correction factors in use (data/corrections.csv or TWR_CORRECTIONS_FILE): price = model price x (1 + a / 100) for the
    row of make + model + location + age (age = quote year - mfg year). The file is re-read when it changes; `error` says why a
    changed file was refused (the previous table stays in use); rows naming no catalogue model are listed (they never apply)."""
    return engine().corrections.current().info()


@app.post("/api/predict", tags=["price"])
def predict(bike: Bike, _: str = Depends(current_user)):
    return _call(engine().price, bike.make, bike.model_key, bike.variant_id or None, bike.mfg_year, bike.owner_count,
                 bike.odometer_km, bike.city, bike.quote_date, mfg_month=bike.mfg_month, registration=bike.registration_number,
                 hp_status=bike.hp_status)
