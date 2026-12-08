"""End-to-end deterministic table & checkpoint audit test for Paper 2 v2.3."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np

from collision_zone.three_predicates import ClinicalContract
from run_paper2_v2_3_remediation import compute_bagged_voi_from_split_posteriors
from verify_paper2_v3_tables import run_verification


def test_paper2_v3_checkpoints_and_table_ledger_reconcile() -> None:
    res = run_verification(verbose=False)
    assert res["status"] == "VERIFIED_OK"
    assert res["total_encounters_reconciled"] == 600154


def test_bagged_voi_zero_cost_nonempty_panel_does_not_abstain() -> None:
    rng = np.random.default_rng(7)
    n = 600
    p1 = rng.uniform(0.02, 0.14, size=n)
    p2 = np.clip(p1 + rng.normal(0.0, 0.05, size=n), 0.005, 0.50)
    y = rng.binomial(1, p2)
    contract = ClinicalContract(cost_fp=1.0, cost_fn=15.0, target_precision=0.30, per_instance_query_cost=0.03)
    res_free = compute_bagged_voi_from_split_posteriors(y, p1, p2, p1, p2, 0.0, contract)
    assert float(res_free["query_rate"]) > 0.50
    res_empty = compute_bagged_voi_from_split_posteriors(y, p1, p1.copy(), p1, p1.copy(), 0.0, contract)
    assert float(res_empty["query_rate"]) == 0.0
