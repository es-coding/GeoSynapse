from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, FiniteFloat
from engine import A, NAMES, estimate, simulate
from pathlib import Path
import numpy as np
import csv

ROOT = Path(__file__).parent
app = FastAPI(title="Cellular positioning lab", version="1.0")
models = []
for i in range(3):
    with np.load(ROOT / f"model{i}.npz") as params:
        models.append(dict(params))
with open(ROOT / "metrics.csv") as file:
    metrics = list(csv.DictReader(file))

class Fingerprint(BaseModel):
    dbm: list[FiniteFloat] = Field(min_length=4, max_length=4)

@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")

@app.post("/predict")
def predict(body: Fingerprint):
    s = np.array(body.dbm)
    if np.any((s < -200) | (s > 0)):
        raise HTTPException(422, "Expected four simulated powers from -200 to 0 dBm")
    points = estimate(s[None], models)[0]
    return dict(serving="ABCD"[s.argmax()], positions=dict(zip(NAMES, points.tolist())),
                offset=(points[-1]-points[0]).tolist())

@app.get("/demo/{sample}")
def demo(sample: int, noise: int = Query(3)):
    if not 1 <= sample <= 100 or noise not in (0,2,3,4,6,10):
        raise HTTPException(422, "Use samples 1-100 and noise 0,2,3,4,6,10")
    s,p,f = simulate(A, noise)
    j = np.flatnonzero(f==0)[sample-1]
    result = predict(Fingerprint(dbm=s[j].tolist()))
    return dict(**result, actual=p[j].tolist(), dbm=s[j].tolist(), anchors=A.tolist(),
                metrics=[r for r in metrics if int(r['noise'])==noise])
