"""Change at the Ghana point labels: (A) cosine similarity of each year's AEF embedding to
the label-year (2025) embedding, per class; (B) a kNN on 2025 embeddings (5 classes,
spatial block CV) applied to every year: share of points that still look like their
class, and what the mining points look like in earlier years.

Paper appendix on the mining sites (app:mining). Code as run on 2026-11-01 (only
ruff-formatted); the run wrote analyse_centre.txt and analyse_mean5.txt (sources key
galamsey_change).
Usage: uv run python scripts/supplement/galamsey_change_analyse.py <emb_aef.npz> [centre|mean5] <holdout_cells.json>
"""

import json
import sys

import h3
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

d = np.load(sys.argv[1], allow_pickle=True)
feat = sys.argv[2] if len(sys.argv) > 2 else "centre"
E, years, cls = d[feat], d["years"], d["cls"]
ok = np.isfinite(E).all(axis=(1, 2))
print(f"{feat}: {ok.sum()} of {len(ok)} points with all 7 years")
E, cls, lat, lon = E[ok], cls[ok], d["lat"][ok], d["lon"][ok]
ref = list(years).index(2025)
hold = set(json.load(open(sys.argv[3]))["cells"])  # noqa: SIM115
cell = np.array([h3.latlng_to_cell(a, o, 6) for a, o in zip(lat, lon, strict=True)])
held = np.isin(cell, list(hold))
big = cell == "86752b537ffffff"
classes = ["Galamsey", "Oil Palm", "Rubber", "Open/Degraded Forest", "Cocoa"]

print("\n(A) median cosine similarity to the 2025 embedding")
cos = np.einsum("nyk,nk->ny", E, E[:, ref]) / (
    np.linalg.norm(E, axis=2) * np.linalg.norm(E[:, ref], axis=1)[:, None]
)
rows = {c: np.median(cos[cls == c], axis=0) for c in classes}
print(pd.DataFrame(rows, index=years).T.round(3).to_string())
print("\nshare with cosine < 0.5 to 2025")
print(
    pd.DataFrame({c: (cos[cls == c] < 0.5).mean(axis=0) for c in classes}, index=years)
    .T.round(3)
    .to_string()
)

print("\n(B) kNN (k=15) on 2025 embeddings, 0.1 deg block CV; predicted class per year")
block = (np.floor(lat / 0.1) * 1000 + np.floor(lon / 0.1)).astype(int)
fold = pd.Series(block).astype("category").cat.codes.to_numpy() % 5
pred = np.empty((len(cls), len(years)), object)
for f in range(5):
    tr, te = fold != f, fold == f
    knn = KNeighborsClassifier(15, metric="cosine").fit(E[tr, ref], cls[tr])
    for yi in range(len(years)):
        pred[te, yi] = knn.predict(E[te, yi])
same = pred == cls[:, None]
print("share predicted as own class:")
print(
    pd.DataFrame({c: same[cls == c].mean(axis=0) for c in classes}, index=years)
    .T.round(3)
    .to_string()
)
for name, m in (
    ("all mining points", cls == "Galamsey"),
    ("held-out mining points", (cls == "Galamsey") & held),
    ("mining points in cell 86752b537ffffff", (cls == "Galamsey") & big),
):
    print(f"\n{name} (n {m.sum()}): predicted class per year")
    t = pd.DataFrame(
        {y: pd.Series(pred[m, yi]).value_counts(normalize=True) for yi, y in enumerate(years)}
    ).fillna(0)
    print(t.round(3).to_string())
np.savez_compressed(
    sys.argv[1].replace(".npz", f"_{feat}_pred.npz"),
    pred=pred.astype(str),
    cls=cls,
    cos=cos,
    held=held,
    big=big,
    cell=cell,
)
