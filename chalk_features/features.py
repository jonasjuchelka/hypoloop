"""Chalk features: one row of context per X-ray (Chalk's 'Features' job).

Deploy once from this folder:  cp ../datatest/chalk.yaml . && chalk apply
Then fill it:                  python upload.py
"""
from chalk.features import features


@features
class XRay:
    id: int                 # dataset row
    patient_id: int
    view: str               # AP or PA
    followup: int           # 0 = first scan
    age: float
    sex: str
    split: str              # train / val / test (by patient)
    pneumothorax: bool
    model_score: float      # audited model (probe) output
    concepts_on: str        # JSON list of selected concepts active on this X-ray
