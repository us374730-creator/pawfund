"""FastAPI backend: story generation + online ask-amount bandit with propensity logging.
Run: uvicorn app.main:app --reload
"""
import json, os, sqlite3, time, uuid
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pawfund.bandit import LinTS, K
from pawfund.simulator import AMOUNTS, FEATURES
from pawfund.llm import generate_story

DB = os.getenv("DB_PATH", "app.db")
app = FastAPI(title="PawFund API")
rng = np.random.default_rng(0)
bandit = LinTS(len(FEATURES))
_story_cache: dict = {}


def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS bandit_events(
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, context TEXT, action INTEGER,
        amount INTEGER, propensity REAL, reward REAL, created_at REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS campaigns(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, species TEXT, age_months INTEGER,
        title TEXT, story TEXT, photo_url TEXT, goal REAL, raised REAL DEFAULT 0,
        urgency REAL, photo_score REAL, created_at REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS donations(
        id INTEGER PRIMARY KEY AUTOINCREMENT, campaign_id INTEGER, amount REAL,
        payment_ref TEXT, created_at REAL)""")
    return con


class StoryRequest(BaseModel):
    name: str = Field(max_length=50)
    species: str = Field(max_length=30)
    age_months: int = Field(ge=0, le=300)
    health_notes: str = Field(default="", max_length=500)
    goal_rm: float = Field(gt=0, le=50000)


class AskRequest(BaseModel):
    session_id: str
    mobile: int = Field(ge=0, le=1)
    evening: int = Field(ge=0, le=1)
    urgency: float = Field(ge=0, le=1)
    photo: float = Field(ge=0, le=1)
    species_match: int = Field(ge=0, le=1)


class Feedback(BaseModel):
    event_id: int
    donated_rm: float = Field(ge=0, le=50000)


def _x(r: AskRequest):
    return np.array([1, r.mobile, r.evening, r.urgency, r.photo, r.species_match], dtype=float)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate_story")
def story(req: StoryRequest):
    key = req.model_dump_json()
    if key in _story_cache:
        return _story_cache[key]
    try:
        out = generate_story({"name": req.name, "species": req.species,
                              "age_months": req.age_months, "health_notes": req.health_notes}, req.goal_rm)
    except Exception:
        raise HTTPException(502, "Story generation failed, please try again.")
    out["needs_human_review"] = True
    _story_cache[key] = out
    return out


@app.post("/ask")
def ask(req: AskRequest):
    x = _x(req)
    prop = bandit.propensities(x, rng)
    a = int(rng.choice(K, p=prop))
    con = db()
    cur = con.execute("INSERT INTO bandit_events(session_id,context,action,amount,propensity,reward,created_at) "
                      "VALUES(?,?,?,?,?,?,?)", (req.session_id, json.dumps(req.model_dump()), a,
                                                int(AMOUNTS[a]), float(prop[a]), None, time.time()))
    con.commit(); eid = cur.lastrowid; con.close()
    return {"event_id": eid, "suggested_amount_rm": int(AMOUNTS[a]), "propensity": float(prop[a])}


@app.post("/feedback")
def feedback(fb: Feedback):
    con = db()
    row = con.execute("SELECT context, action, reward FROM bandit_events WHERE id=?", (fb.event_id,)).fetchone()
    if not row:
        raise HTTPException(404, "unknown event")
    if row[2] is not None:
        raise HTTPException(409, "feedback already recorded")
    ctx = AskRequest(**json.loads(row[0]))
    bandit.update(_x(ctx), row[1], fb.donated_rm)
    con.execute("UPDATE bandit_events SET reward=? WHERE id=?", (fb.donated_rm, fb.event_id))
    con.commit(); con.close()
    return {"ok": True}


# ---------------- website API ----------------
class CampaignIn(BaseModel):
    name: str = Field(max_length=50)
    species: str = Field(pattern="^(cat|dog|other)$")
    age_months: int = Field(ge=0, le=300)
    title: str = Field(max_length=120)
    story: str = Field(max_length=2000)
    photo_url: str = Field(default="", max_length=500)
    goal: float = Field(gt=0, le=50000)
    urgency: float = Field(ge=0, le=1, default=0.5)


class DonateIn(BaseModel):
    campaign_id: int
    amount: float = Field(gt=0, le=5000)
    event_id: int | None = None


def _photo_score(url: str) -> float:
    # Placeholder heuristic. Swap in the CLIP/Pawpularity model score here when you have trained it.
    return 0.7 if url.startswith("http") else 0.3


def _seed():
    con = db()
    if con.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0] == 0:
        demo = [
            ("Mochi", "cat", 8, "Help Mochi Start Her Healthy Life",
             "Mochi is an 8-month-old rescued cat. She still needs sterilisation and vaccinations before she can be adopted.", 400, 0.6),
            ("Bruno", "dog", 36, "Surgery for Bruno's Injured Leg",
             "Bruno is a gentle 3-year-old dog found with an injured back leg. The rescue is raising funds for his vet treatment.", 1500, 0.9),
            ("Luna", "cat", 24, "Winter Meals for Luna and Friends",
             "Luna is a calm 2-year-old cat waiting for a home. Donations cover food and basic care while she waits.", 250, 0.3),
        ]
        for n, sp, age, t, st, goal, urg in demo:
            con.execute("INSERT INTO campaigns(name,species,age_months,title,story,photo_url,goal,raised,urgency,photo_score,created_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?)", (n, sp, age, t, st, "", goal, 0, urg, 0.3, time.time()))
        con.commit()
    con.close()


_seed()


def _rows(cur):
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


@app.get("/api/campaigns")
def list_campaigns():
    con = db()
    out = _rows(con.execute("SELECT * FROM campaigns ORDER BY id DESC"))
    con.close()
    return out


@app.post("/api/campaigns")
def create_campaign(c: CampaignIn):
    con = db()
    cur = con.execute("INSERT INTO campaigns(name,species,age_months,title,story,photo_url,goal,raised,urgency,photo_score,created_at)"
                      " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (c.name, c.species, c.age_months, c.title, c.story, c.photo_url, c.goal, 0,
                       c.urgency, _photo_score(c.photo_url), time.time()))
    con.commit(); cid = cur.lastrowid; con.close()
    return {"id": cid}


@app.post("/api/donate")
def donate(d: DonateIn):
    """MOCK payment. Real deployment: confirm payment with Billplz/Stripe/FPX first, store only the reference."""
    con = db()
    if not con.execute("SELECT 1 FROM campaigns WHERE id=?", (d.campaign_id,)).fetchone():
        raise HTTPException(404, "unknown campaign")
    ref = "MOCK-" + uuid.uuid4().hex[:10]
    con.execute("INSERT INTO donations(campaign_id,amount,payment_ref,created_at) VALUES(?,?,?,?)",
                (d.campaign_id, d.amount, ref, time.time()))
    con.execute("UPDATE campaigns SET raised = raised + ? WHERE id=?", (d.amount, d.campaign_id))
    if d.event_id is not None:
        row = con.execute("SELECT context, action, reward FROM bandit_events WHERE id=?", (d.event_id,)).fetchone()
        if row and row[2] is None:
            bandit.update(_x(AskRequest(**json.loads(row[0]))), row[1], d.amount)
            con.execute("UPDATE bandit_events SET reward=? WHERE id=?", (d.amount, d.event_id))
    con.commit(); con.close()
    return {"ok": True, "payment_ref": ref}


@app.get("/api/stats")
def stats():
    con = db()
    arms = _rows(con.execute("""SELECT amount AS ask, COUNT(*) AS shown,
        SUM(CASE WHEN reward>0 THEN 1 ELSE 0 END) AS donations,
        SUM(CASE WHEN reward IS NOT NULL THEN 1 ELSE 0 END) AS resolved,
        COALESCE(SUM(reward),0) AS revenue FROM bandit_events GROUP BY amount ORDER BY amount"""))
    tot = con.execute("SELECT COALESCE(SUM(amount),0), COUNT(*) FROM donations").fetchone()
    camps = con.execute("SELECT COUNT(*) FROM campaigns").fetchone()[0]
    con.close()
    for a in arms:
        a["conversion"] = (a["donations"] / a["resolved"]) if a["resolved"] else 0
    return {"arms": arms, "total_raised": tot[0], "donation_count": tot[1], "campaigns": camps}


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="static")
