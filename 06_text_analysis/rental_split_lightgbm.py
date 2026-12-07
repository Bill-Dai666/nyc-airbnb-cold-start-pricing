"""Run the Stage A rental-segment experiment with the team's frozen full LightGBM."""

import json
from functools import partial

from lightgbm_text_check import TEAM, fit_predict
from rental_split_experiment import run_experiment


def run():
    features = json.loads((TEAM / "lightgbm_features.json").read_text(encoding="utf-8"))
    params = json.loads((TEAM / "lightgbm_best_params.json").read_text(encoding="utf-8"))
    fit_base = partial(fit_predict, features=features, params=params)
    return run_experiment("lightgbm", fit_base)


if __name__ == "__main__":
    run()
