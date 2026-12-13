from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.prelaunch_stakeholder_sizing import (
    BILLED_REFRESH,
    CAPTURE_RATIO,
    PAYLOAD_REFRESH,
    _sample,
    calculate,
    profiling_break_even_ecpm,
)


def _base(**updates):
    inputs = {
        "base_feed_ecpm_usd": 8.0,
        "relative_targeting_lift": 0.15,
        "signal_overlap": 0.5,
        "consent_rate": 0.6,
        "actionable_user_share": 0.25,
        "eligible_monthly_impressions": 250.0,
        "contribution_margin": 0.5,
        "independent_revenue_share": 0.3,
        "identity_match_rate": 0.7,
        "independent_integration_cost_usd": 0.01,
    }
    inputs.update(updates)
    return inputs


def test_zero_targeting_lift_produces_zero_incremental_revenue():
    result = calculate(_base(relative_targeting_lift=0.0))
    assert result["delta_ecpm_eligible_usd"] == 0
    assert result["gross_incremental_ad_revenue_usd"] == 0


def test_scenario_algebra_and_measured_refresh_costs():
    result = calculate(_base())
    expected_ecpm = 8 * 0.15 * (1 - 0.5) * CAPTURE_RATIO
    expected_gross = 0.6 * 0.25 * 250 * expected_ecpm / 1000
    assert result["delta_ecpm_eligible_usd"] == pytest.approx(expected_ecpm)
    assert result["gross_incremental_ad_revenue_usd"] == pytest.approx(expected_gross)
    assert result["independent_contribution_usd"] == pytest.approx(
        expected_gross * 0.5 * 0.7 * 0.3 - 0.01
    )
    assert PAYLOAD_REFRESH == pytest.approx(0.000850, abs=1e-6)
    assert BILLED_REFRESH == pytest.approx(0.001336, abs=1e-6)
    assert result["profiling_cost_usd"] == pytest.approx(0.6 * BILLED_REFRESH)
    assert profiling_break_even_ecpm(
        0.0008496209333333333, 0.6, 0.25, 250, 0.5
    ) == pytest.approx(0.045, abs=0.0005)
    assert profiling_break_even_ecpm(
        BILLED_REFRESH, 0.6, 0.25, 250, 0.5
    ) == pytest.approx(0.071, abs=0.0005)


def test_model_does_not_monetize_synthetic_policy_lift():
    source = Path(__file__).resolve().parents[1] / "experiments/prelaunch_stakeholder_sizing.py"
    code = source.read_text()
    assert "policy_lift_per_user" not in code
    assert "delta_vs_behavior" not in code
    assert "oracle_capture_ratio" in code


def test_sampling_is_reproducible_under_fixed_seed():
    first = _sample(np.random.default_rng(20261212), 1000)
    second = _sample(np.random.default_rng(20261212), 1000)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
