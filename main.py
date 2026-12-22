import os, random, uuid, hashlib, datetime as dt
from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import jwt
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, Text, func
from sqlalchemy.orm import declarative_base, sessionmaker, Session
import ml

DB_URL = os.getenv("DATABASE_URL", "sqlite:///./recoveriq.db")  # postgresql://user:pw@host/db for PostgreSQL
engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine); Base = declarative_base()
SECRET = os.getenv("JWT_SECRET", "dev-secret"); ACTIVE_MODEL = os.getenv("SCORE_MODE", "rule")  # rule | ml
QUIET = (21, 8); FREQ_CAP = 3  # no nudges 21:00-08:00; max 3 per 7 days
now = lambda: dt.datetime.utcnow()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True); username = Column(String, unique=True); pw = Column(String); role = Column(String)
    name = Column(String); city = Column(String); pin = Column(String); perf = Column(Float, default=.5)
class Case(Base):
    __tablename__ = "cases"
    id = Column(Integer, primary_key=True); account_no = Column(String, unique=True)  # one case per account
    borrower = Column(String); phone = Column(String); city = Column(String); state = Column(String); pin = Column(String)
    dpd = Column(Integer); missed_emi = Column(Integer); overdue_amt = Column(Float); emi = Column(Float); principal = Column(Float)
    delinq12 = Column(Integer); days_since_pay = Column(Integer); partial = Column(Boolean, default=False)
    income = Column(Float); bureau = Column(Integer); avg_days_late = Column(Float); loan_type = Column(String)
    dispute = Column(Boolean, default=False); status = Column(String, default="Open")  # Open|Paid|Escalated|Disputed
    rule_score = Column(Integer); ml_score = Column(Integer); lr_score = Column(Integer); score = Column(Integer)
    bucket = Column(String); override_bucket = Column(String); reasons = Column(Text); ml_reasons = Column(Text)
    priority = Column(Float); channel = Column(String); next_action = Column(String); agent_id = Column(Integer)
    sentiment = Column(Float, default=0); call_rate = Column(Float, default=.5); nudge_click = Column(Float, default=.3)
class Activity(Base):
    __tablename__ = "activities"
    id = Column(Integer, primary_key=True); client_id = Column(String, unique=True); case_id = Column(Integer); user_id = Column(Integer)
    kind = Column(String); outcome = Column(String); note = Column(Text); lat = Column(Float); lng = Column(Float); ts = Column(DateTime, default=now)
class PTP(Base):
    __tablename__ = "ptps"
    id = Column(Integer, primary_key=True); case_id = Column(Integer); amount = Column(Float); due = Column(DateTime); status = Column(String, default="Pending")
class Payment(Base):
    __tablename__ = "payments"
    id = Column(Integer, primary_key=True); case_id = Column(Integer); ref = Column(String, unique=True); amount = Column(Float)
    mode = Column(String); status = Column(String, default="Pending"); receipt = Column(String); ts = Column(DateTime, default=now)
class Audit(Base):
    __tablename__ = "audit"
    id = Column(Integer, primary_key=True); ts = Column(DateTime, default=now); actor = Column(String); case_id = Column(Integer)
    action = Column(String); old = Column(Text); new = Column(Text)

def audit(db, actor, case_id, action, old="", new=""):
    db.add(Audit(actor=actor, case_id=case_id, action=action, old=str(old), new=str(new)))

def features(db, c):
    t90 = now() - dt.timedelta(days=90)
    ptps = db.query(PTP).filter(PTP.case_id == c.id).all()
    broken = sum(1 for p in ptps if p.status == "Broken" and p.due >= t90)
    nudges = db.query(Activity).filter(Activity.case_id == c.id, Activity.kind == "nudge").count()
    calls = db.query(Activity).filter(Activity.case_id == c.id, Activity.kind == "call").all()
    ans = sum(1 for a in calls if a.outcome == "answered")
    contact = "unreachable" if (calls and ans == 0 and len(calls) >= 3) else "no_reply" if nudges >= 3 and c.nudge_click < .1 else "responsive"
    valid = any(p.status == "Pending" and p.due > now() for p in ptps)
    return {"dpd": c.dpd, "missed_emi": c.missed_emi, "overdue_ratio": c.overdue_amt / max(c.emi, 1), "delinq12": c.delinq12,
            "emi_income": c.emi / max(c.income, 1), "bureau": c.bureau, "avg_days_late": c.avg_days_late, "days_since_pay": c.days_since_pay,
            "partial": int(c.partial), "ptp_broken_ratio": broken / max(len(ptps), 1), "broken_ptp_90d": broken,
            "call_rate": ans / len(calls) if calls else c.call_rate, "nudge_click": c.nudge_click, "sentiment": c.sentiment,
            "contact": contact, "valid_ptp": valid}

def rescore(db, c, actor="system", why="rescore"):
    if c.status == "Paid": return
    f = features(db, c); old = (c.score, c.bucket)
    rs, rr, force = ml.rule_score(f); mls, lrs, mr = ml.ml_score(f)
    c.rule_score, c.ml_score, c.lr_score = rs, mls, lrs
    c.score = mls if ACTIVE_MODEL == "ml" else rs
    c.reasons, c.ml_reasons = "; ".join(rr), "; ".join(mr)
    c.bucket = ml.bucket(c.score, force)
    if c.dispute: c.status, c.channel, c.next_action = "Disputed", "Dispute owner", "Scoring actions paused; routed to dispute owner"
    else:
        b = c.override_bucket or c.bucket
        c.channel, c.next_action = ml.ACTION[b]
        if f["valid_ptp"]: c.next_action += " (escalation held until PTP date)"
        if b == "Critical": c.status = "Escalated"
    c.priority = c.score * c.overdue_amt
    if old != (c.score, c.bucket): audit(db, actor, c.id, f"RISK_{why}", old, f"{c.score}/{c.bucket} | {c.reasons}")

def allocate(db, c, actor="system"):
    b = c.override_bucket or c.bucket
    if b not in ("High", "Critical") or c.status in ("Paid", "Disputed"): return
    agents = db.query(User).filter(User.role == "agent").all()
    load = {a.id: db.query(Case).filter(Case.agent_id == a.id, Case.status != "Paid").count() for a in agents}
    sc = lambda a: a.perf * 50 + (30 if a.pin[:3] == c.pin[:3] else 15 if a.city == c.city else 0) - load[a.id] * 2
    pool = sorted(agents, key=sc, reverse=True)
    best = max(agents, key=lambda a: a.perf) if b == "Critical" else pool[0]
    if c.agent_id != best.id: audit(db, actor, c.id, "ALLOCATE", c.agent_id, best.username); c.agent_id = best.id

def seed(db):
    if db.query(User).count(): return
    h = lambda p: hashlib.sha256(p.encode()).hexdigest()
    cities = [("Mumbai","Maharashtra","400018"),("Pune","Maharashtra","411001"),("Delhi","Delhi","110001"),("Bengaluru","Karnataka","560001")]
    for i, (cty, st, pin) in enumerate(cities):
        db.add(User(username=f"agent{i+1}", pw=h("demo123"), role="agent", name=f"Agent {i+1}", city=cty, pin=pin, perf=round(random.uniform(.4, .9), 2)))
    for u, r, n in [("mgr2","manager_l2","L2 Manager"),("mgr1","manager_l1","L1 Manager"),("exec","executive","Executive")]:
        db.add(User(username=u, pw=h("demo123"), role=r, name=n, city="Mumbai", pin="400001"))
    db.commit(); random.seed(3)
    names = ["Ravi Kumar","Sneha Patil","Amit Shah","Priya Nair","Imran Khan","Deepa Rao","Vikram Singh","Anita Das","Rahul Jain","Meena Iyer"]
    for i in range(80):
        cty, st, pin = random.choice(cities); emi = random.randint(4, 25) * 1000; m = random.randint(1, 5)
        db.add(Case(account_no=f"LN{100000+i}", borrower=random.choice(names), phone=f"98{random.randint(10000000,99999999)}", city=cty, state=st,
            pin=pin[:3] + str(random.randint(100, 999)), dpd=random.choice([8,20,35,50,75,95,120]), missed_emi=m, overdue_amt=emi * m * random.uniform(.8, 1.2),
            emi=emi, principal=emi * random.randint(20, 60), delinq12=random.randint(0, 4), days_since_pay=random.randint(5, 150),
            partial=random.random() < .15, income=emi * random.uniform(2.5, 8), bureau=random.randint(480, 820), avg_days_late=random.uniform(0, 30),
            loan_type=random.choice(["Personal","Auto","Home","Business"]), call_rate=random.random(), nudge_click=random.random() * .6,
            sentiment=random.uniform(-.8, .8)))
    db.commit()
    for c in db.query(Case).all(): rescore(db, c, why="initial"); allocate(db, c)
    db.commit()

Base.metadata.create_all(engine)
app = FastAPI(title="RecoverIQ")
with SessionLocal() as _db: seed(_db)
def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()
def user(authorization: str = Header(None), db: Session = Depends(get_db)):
    try: p = jwt.decode(authorization.split()[1], SECRET, algorithms=["HS256"])
    except Exception: raise HTTPException(401, "Invalid token")
    return db.get(User, p["uid"])
def need(u, *roles):
    if u.role not in roles: raise HTTPException(403, "Not permitted for your role")
mask = lambda p: p[:2] + "XXXXXX" + p[-2:]
def out(c, u):
    d = {k: getattr(c, k) for k in ["id","account_no","borrower","city","state","pin","dpd","missed_emi","overdue_amt","emi","score","rule_score","ml_score","lr_score",
        "bucket","override_bucket","reasons","ml_reasons","priority","channel","next_action","agent_id","status","loan_type","sentiment"]}
    d["phone"] = c.phone if u.role.startswith("manager") else mask(c.phone)
    d["disagree"] = abs((c.rule_score or 0) - (c.ml_score or 0)) >= 20
    return d

class Login(BaseModel): username: str; password: str
@app.post("/api/login")
def login(b: Login, db: Session = Depends(get_db)):
    u = db.query(User).filter(User.username == b.username, User.pw == hashlib.sha256(b.password.encode()).hexdigest()).first()
    if not u: raise HTTPException(401, "Bad credentials")
    return {"token": jwt.encode({"uid": u.id, "exp": now() + dt.timedelta(hours=12)}, SECRET), "user": {"id": u.id, "name": u.name, "role": u.role}}

@app.get("/api/cases")
def cases(u: User = Depends(user), db: Session = Depends(get_db)):
    q = db.query(Case)
    if u.role == "agent": q = q.filter(Case.agent_id == u.id)
    return [out(c, u) for c in q.order_by(Case.priority.desc()).all()]

class Act(BaseModel):
    client_id: str; case_id: int; kind: str; outcome: Optional[str] = None; note: Optional[str] = None
    lat: Optional[float] = None; lng: Optional[float] = None; ptp_amount: Optional[float] = None; ptp_date: Optional[str] = None; channel: Optional[str] = None
def apply(db, u, a: Act):
    if db.query(Activity).filter(Activity.client_id == a.client_id).first(): return "duplicate"  # idempotent sync
    c = db.get(Case, a.case_id)
    if not c or (u.role == "agent" and c.agent_id != u.id): raise HTTPException(403, "Not your case")
    if a.kind == "nudge":
        h = now().hour
        if h >= QUIET[0] or h < QUIET[1]: audit(db, u.username, c.id, "NUDGE_BLOCKED_QUIET_HOURS"); return "blocked: quiet hours"
        if db.query(Activity).filter(Activity.case_id == c.id, Activity.kind == "nudge", Activity.ts > now() - dt.timedelta(days=7)).count() >= FREQ_CAP:
            audit(db, u.username, c.id, "NUDGE_BLOCKED_FREQ_CAP"); return "blocked: frequency cap"
    db.add(Activity(client_id=a.client_id, case_id=c.id, user_id=u.id, kind=a.kind, outcome=a.outcome, note=a.note, lat=a.lat, lng=a.lng))
    if a.note: c.sentiment = round((c.sentiment + ml.sentiment(a.note)) / 2, 2)
    if a.ptp_amount and a.ptp_date: db.add(PTP(case_id=c.id, amount=a.ptp_amount, due=dt.datetime.fromisoformat(a.ptp_date)))
    if a.outcome == "dispute": c.dispute = True
    audit(db, u.username, c.id, a.kind.upper(), "", f"{a.outcome} {a.note or ''} gps={a.lat},{a.lng}")
    db.flush(); rescore(db, c, u.username, a.kind); allocate(db, c, u.username); return "ok"

@app.post("/api/activity")
def activity(a: Act, u: User = Depends(user), db: Session = Depends(get_db)):
    r = apply(db, u, a); db.commit(); return {"result": r}
@app.post("/api/sync")
def sync(items: List[Act], u: User = Depends(user), db: Session = Depends(get_db)):
    res = {a.client_id: apply(db, u, a) for a in items}; db.commit(); return res

@app.get("/api/cases/{cid}")
def detail(cid: int, u: User = Depends(user), db: Session = Depends(get_db)):
    c = db.get(Case, cid)
    if not c or (u.role == "agent" and c.agent_id != u.id): raise HTTPException(403)
    f = lambda m: [{k: str(v) for k, v in r.__dict__.items() if not k.startswith("_")} for r in db.query(m).filter(m.case_id == cid).order_by(m.id.desc()).all()]
    return {"case": out(c, u), "activities": f(Activity), "ptps": f(PTP), "payments": f(Payment), "audit": f(Audit)}

@app.post("/api/cases/{cid}/payment")
def pay(cid: int, amount: float, mode: str = "link", u: User = Depends(user), db: Session = Depends(get_db)):
    c = db.get(Case, cid); ref = "rzp_" + uuid.uuid4().hex[:10]
    db.add(Payment(case_id=cid, ref=ref, amount=amount, mode=mode)); audit(db, u.username, cid, "PAYMENT_REQUESTED", "", f"{ref} {amount}")
    db.commit(); return {"ref": ref, "link": f"https://pay.mock/{ref}", "note": "Pending - NOT paid until gateway confirms"}
class Hook(BaseModel): ref: str; status: str
@app.post("/api/payments/webhook")  # Razorpay webhook stand-in; no auth in demo (verify signature in prod)
def webhook(h: Hook, db: Session = Depends(get_db)):
    p = db.query(Payment).filter(Payment.ref == h.ref).first()
    if not p: raise HTTPException(404)
    if p.status == "Confirmed": return {"result": "duplicate ignored"}  # no duplicate posting
    p.status = "Confirmed" if h.status == "captured" else "Failed"
    c = db.get(Case, p.case_id)
    if p.status == "Confirmed":
        p.receipt = f"RCPT-{p.id:05d}"; c.overdue_amt = max(0, c.overdue_amt - p.amount); c.days_since_pay = 0
        if c.overdue_amt <= 1: c.status, c.score, c.bucket, c.priority = "Paid", 0, "Low", 0
        for t in db.query(PTP).filter(PTP.case_id == c.id, PTP.status == "Pending"): t.status = "Fulfilled"
    audit(db, "gateway", c.id, "PAYMENT_" + p.status.upper(), "", f"{p.ref} {p.amount} {p.receipt}")
    if c.status != "Paid": c.partial = True; rescore(db, c, "gateway", "payment")
    db.commit(); return {"result": p.status, "receipt": p.receipt}

class Ov(BaseModel): bucket: str; reason: str
@app.post("/api/cases/{cid}/override")
def override(cid: int, b: Ov, u: User = Depends(user), db: Session = Depends(get_db)):
    need(u, "manager_l1", "manager_l2"); c = db.get(Case, cid)
    audit(db, u.username, cid, "MANAGER_OVERRIDE", c.override_bucket or c.bucket, f"{b.bucket} ({b.reason})")
    c.override_bucket = b.bucket; rescore(db, c, u.username, "override"); allocate(db, c, u.username); db.commit(); return out(c, u)
@app.post("/api/run-cycle")
def cycle(u: User = Depends(user), db: Session = Depends(get_db)):
    need(u, "manager_l1", "manager_l2")
    for p in db.query(PTP).filter(PTP.status == "Pending", PTP.due < now()):
        p.status = "Broken"; audit(db, "system", p.case_id, "PTP_BROKEN", "", p.due)
    db.flush()
    for c in db.query(Case).all(): rescore(db, c, u.username, "cycle"); allocate(db, c, u.username)
    db.commit(); return {"ok": True}
@app.post("/api/intake")
def intake(rows: List[dict], u: User = Depends(user), db: Session = Depends(get_db)):
    need(u, "manager_l1"); n = 0
    for r in rows:
        if db.query(Case).filter(Case.account_no == r["account_no"]).first(): continue  # prevent duplicate cases
        c = Case(**r); db.add(c); db.flush(); rescore(db, c, u.username, "intake"); allocate(db, c); n += 1
    db.commit(); return {"created": n}

@app.get("/api/dashboard")
def dash(u: User = Depends(user), db: Session = Depends(get_db)):
    need(u, "manager_l1", "manager_l2", "executive")
    cs = db.query(Case).all(); rec = db.query(func.coalesce(func.sum(Payment.amount), 0)).filter(Payment.status == "Confirmed").scalar()
    over = sum(c.overdue_amt for c in cs if c.status != "Paid")
    age = {"1-30": 0, "31-60": 0, "61-90": 0, "90+": 0}
    for c in cs: age["1-30" if c.dpd <= 30 else "31-60" if c.dpd <= 60 else "61-90" if c.dpd <= 90 else "90+"] += 1
    sent = {}
    for c in cs: sent.setdefault(c.city, []).append(c.sentiment)
    return {"total": len(cs), "recovered": rec, "outstanding": over, "collection_rate": round(rec / (rec + over) * 100, 1) if rec + over else 0,
        "buckets": {b: sum(1 for c in cs if (c.override_bucket or c.bucket) == b) for b in ["Low","Medium","High","Critical"]},
        "escalated": sum(c.status == "Escalated" for c in cs), "disputed": sum(c.status == "Disputed" for c in cs),
        "broken_ptp": db.query(PTP).filter(PTP.status == "Broken").count(), "upcoming_ptp": db.query(PTP).filter(PTP.status == "Pending").count(),
        "ageing": age, "sentiment_city": {k: round(sum(v) / len(v), 2) for k, v in sent.items()},
        "disagreements": sum(abs((c.rule_score or 0) - (c.ml_score or 0)) >= 20 for c in cs), "score_mode": ACTIVE_MODEL,
        "visits": [{"agent": db.get(User, a.user_id).name, "case": a.case_id, "lat": a.lat, "lng": a.lng, "ts": str(a.ts)} for a in
                   db.query(Activity).filter(Activity.kind == "visit").order_by(Activity.id.desc()).limit(8)]}
@app.get("/api/leaderboard")
def board(u: User = Depends(user), db: Session = Depends(get_db)):
    rows = []
    for a in db.query(User).filter(User.role == "agent"):
        ids = [c.id for c in db.query(Case).filter(Case.agent_id == a.id)]
        got = db.query(func.coalesce(func.sum(Payment.amount), 0)).filter(Payment.case_id.in_(ids or [0]), Payment.status == "Confirmed").scalar()
        rows.append({"agent": a.name, "assigned": len(ids), "recovered": got, "visits": db.query(Activity).filter(Activity.user_id == a.id, Activity.kind == "visit").count()})
    return sorted(rows, key=lambda r: -r["recovered"])  # real recorded data only
@app.get("/api/audit")
def aud(u: User = Depends(user), db: Session = Depends(get_db)):
    need(u, "manager_l1", "manager_l2", "executive")
    return [{"ts": str(a.ts)[:19], "actor": a.actor, "case": a.case_id, "action": a.action, "old": a.old, "new": a.new} for a in db.query(Audit).order_by(Audit.id.desc()).limit(60)]

app.mount("/static", StaticFiles(directory="static"), name="static")
@app.get("/")
def index(): return FileResponse("static/index.html")
