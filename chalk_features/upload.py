"""Uploads the X-ray context table to Chalk (online + offline store) with multi_upload_features."""
import json
import os

import numpy as np
import pandas as pd
from chalk.client import ChalkClient

from features import XRay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    meta = pd.read_parquet(os.path.join(ROOT, "data", "meta.parquet"))
    rows = np.load(os.path.join(ROOT, "data", "emb_rows.npy"))
    probe = pd.Series(np.load(os.path.join(ROOT, "data", "probe.npy")), index=rows)
    concepts = json.load(open(os.path.join(ROOT, "out", "concepts.json")))
    acts = np.load(os.path.join(ROOT, "runs", "acts_seed0.npy"))
    on = {int(r): [c["name"] for c in concepts if acts[i, c["neuron"]] > 0] for i, r in enumerate(rows)}
    m = meta.set_index("row").loc[rows]
    records = [{XRay.id: int(r), XRay.patient_id: int(x.patient_id), XRay.view: str(x.view),
                XRay.followup: int(x.followup), XRay.age: float(x.age), XRay.sex: str(x.sex),
                XRay.split: str(x.split), XRay.pneumothorax: bool(x.target),
                XRay.model_score: float(probe[r]), XRay.concepts_on: json.dumps(on[int(r)])}
               for r, x in zip(rows, m.itertuples())]
    client = ChalkClient()
    for s in range(0, len(records), 5000):
        client.multi_upload_features(records[s:s + 5000])
        print(f"uploaded {min(s + 5000, len(records))}/{len(records)}")


if __name__ == "__main__":
    main()
