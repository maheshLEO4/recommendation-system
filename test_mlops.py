"""Checks for mlops.py, run in a temporary folder. Run: python test_mlops.py"""
import os
import tempfile

import pandas as pd

import mlops
from test_recommender import toy

tmp = tempfile.mkdtemp()
mlops.MODELS, mlops.LOGS = os.path.join(tmp, "models"), os.path.join(tmp, "logs")
mlops.REPORTS, mlops.TRACKING = os.path.join(tmp, "reports"), tmp
data = os.path.join(tmp, "data.csv")
toy().assign(discounted_price="100").to_csv(data, index=False)
shifted = os.path.join(tmp, "new.csv")
pd.read_csv(data).query("category.str.startswith('Home')").to_csv(shifted, index=False)

assert all(v < 0.01 for v in mlops.data_drift(data, data).values())
assert mlops.data_drift(data, shifted)["category"] > mlops.PSI_LIMIT

assert mlops.retrain(data) and mlops.retrain(data)
assert mlops.registry()["current"] == 2
assert mlops.rollback() and mlops.registry()["current"] == 1
assert not mlops.rollback()

assert mlops.retrain(data, canary=True)
assert mlops.registry()["current"] == 1 and mlops.registry()["canary"] == 3
assert mlops.finish_canary(False) and mlops.registry()["current"] == 1
assert mlops.retrain(data, canary=True) and mlops.finish_canary(True)
assert mlops.registry()["current"] == 4
tests = mlops.statistical_tests(data, data)
assert tests["KL category"]["statistic"] < 0.01 and tests["KS rating"]["p_value"] > 0.99
assert mlops.adwin_changes([0] * 500 + [1] * 500) and not mlops.adwin_changes([0] * 1000)
assert os.path.exists(mlops.evidently_report(data, shifted))

mlops.log_event("view", product_id="B")
mlops.log_event("recommendation_click", product_id="C")
assert mlops.usage()[1]["click_through_rate"].iloc[0] == 0.5
mlops.monitor()
print("All MLOps checks passed")
