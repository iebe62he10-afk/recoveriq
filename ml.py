"""Rule scorecard + ML (LogReg baseline, calibrated LightGBM, SHAP top-3). ML is trained on SYNTHETIC data - demo only."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
try:
    from lightgbm import LGBMClassifier as GBM
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier as GBM
try: import shap
except Exception: shap = None

FEATS = ["dpd","missed_emi","overdue_ratio","delinq12","emi_income","bureau","avg_days_late","days_since_pay",
         "partial","ptp_broken_ratio","call_rate","nudge_click","sentiment"]

def synth(n=3000, seed=7):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"dpd": r.integers(1,150,n), "missed_emi": r.integers(1,6,n), "overdue_ratio": r.uniform(.5,5,n),
        "delinq12": r.integers(0,5,n), "emi_income": r.uniform(.1,.7,n), "bureau": r.integers(450,850,n),
        "avg_days_late": r.uniform(0,40,n), "days_since_pay": r.integers(1,200,n), "partial": r.integers(0,2,n),
        "ptp_broken_ratio": r.uniform(0,1,n), "call_rate": r.uniform(0,1,n), "nudge_click": r.uniform(0,1,n),
        "sentiment": r.uniform(-1,1,n)})
    z = (.02*d.dpd + .5*d.missed_emi + .4*d.overdue_ratio + .3*d.delinq12 + 2*d.emi_income - .004*(d.bureau-650)
         + .02*d.avg_days_late + .006*d.days_since_pay - .9*d.partial + 1.5*d.ptp_broken_ratio - 1.2*d.call_rate
         - 1.0*d.nudge_click - .8*d.sentiment - 4.5 + r.normal(0,.8,n))
    return d, (1/(1+np.exp(-z)) > r.uniform(size=n)).astype(int)

X, y = synth()
LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
BASE = GBM(n_estimators=150, max_depth=4, verbose=-1).fit(X, y) if GBM.__module__.startswith("lightgbm") else GBM().fit(X, y)
CAL = CalibratedClassifierCV(GBM(n_estimators=150, max_depth=4, verbose=-1) if GBM.__module__.startswith("lightgbm") else GBM(), method="isotonic", cv=3).fit(X, y)
EXPL = shap.TreeExplainer(BASE) if shap else None
LABEL = {"dpd":"High days past due","missed_emi":"Many missed EMIs","overdue_ratio":"Overdue amount large vs EMI","delinq12":"Past delinquency",
 "emi_income":"EMI heavy vs income","bureau":"Weak bureau score","avg_days_late":"Habitually pays late","days_since_pay":"Long since last payment",
 "partial":"Recent partial payment","ptp_broken_ratio":"Broken promises","call_rate":"Low call connect rate","nudge_click":"Ignores nudges","sentiment":"Negative borrower sentiment"}

def ml_score(f):
    row = pd.DataFrame([[f[k] for k in FEATS]], columns=FEATS)
    p = float(CAL.predict_proba(row)[0,1]); pl = float(LR.predict_proba(row)[0,1])
    if EXPL:
        sv = EXPL.shap_values(row); sv = sv[1] if isinstance(sv, list) else sv
        sv = np.array(sv)[0] if np.array(sv).ndim==2 else np.array(sv)[0,:,1]
    else: sv = BASE.feature_importances_ * (row.iloc[0].values - X.mean().values)
    top = np.argsort(-np.abs(sv))[:3]
    return round(p*100), round(pl*100), [f"{LABEL[FEATS[i]]} ({'+' if sv[i]>0 else '-'})" for i in top]

def band(v, cuts, pts):
    for c, p in zip(cuts, pts):
        if v <= c: return p
    return pts[-1]

def rule_score(c, default_n=3):
    pts = {
     "DPD": band(c["dpd"], [15,30,60,90], [5,12,22,30,35]),
     "Missed EMIs": {1:3,2:8,3:12}.get(c["missed_emi"], 15 if c["missed_emi"]>=4 else 0),
     "Overdue/EMI": 2 if c["overdue_ratio"]<1.5 else 6 if c["overdue_ratio"]<=3 else 10,
     "Broken PTPs (90d)": [0,8,15][min(c["broken_ptp_90d"],2)],
     "Contactability": {"responsive":0,"no_reply":5,"unreachable":10}[c["contact"]],
     "Delinquent episodes": 0 if c["delinq12"]==0 else 5 if c["delinq12"]<=2 else 10,
     "Days since payment": 0 if c["days_since_pay"]<30 else 3 if c["days_since_pay"]<=90 else 5}
    adj = (-10 if c["partial"] else 0) + (-10 if c["valid_ptp"] else 0)
    s = max(0, min(100, sum(pts.values()) + adj))
    reasons = [f"{k}: +{v} pts" for k, v in sorted(pts.items(), key=lambda x: -x[1])[:3]]
    force = c["missed_emi"] >= default_n or c["dpd"] > 90
    return s, reasons, force

def bucket(s, force_high=False):
    b = "Low" if s<=30 else "Medium" if s<=60 else "High" if s<=80 else "Critical"
    return "High" if force_high and b in ("Low","Medium") else b

ACTION = {"Low":("Digital","Automated SMS/WhatsApp/email nudge + payment link; re-score in 7 days"),
 "Medium":("Digital + Tele-call","Tele-call to capture PTP, plus nudge"),
 "High":("Field","Allocate field agent; visit within 48h with GPS check-in"),
 "Critical":("Field + Manager","Senior agent visit within 24h; auto-escalate to L2 manager")}
POS = ["pay","paid","will pay","salary","soon","sorry","arrange","tomorrow","friday","committed"]
NEG = ["lost job","job loss","no money","cannot","can't","refuse","dispute","hospital","medical","angry","unemployed","closed","business loss"]
def sentiment(t):
    t = t.lower(); s = sum(w in t for w in POS) - sum(w in t for w in NEG)
    return max(-1, min(1, s/3))
