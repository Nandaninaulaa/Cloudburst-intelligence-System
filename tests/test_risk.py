import math

import pytest

from src.prediction.agents import (
    CommunicationAgent,
    EvacuationPlanningAgent,
    RiskAssessmentAgent,
)
from src.prediction.risk_utils import RISK_THRESHOLDS, risk_label


@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "LOW"),
        (20, "LOW"),
        (40, "LOW"),
        (40.0001, "MODERATE"),
        (65, "MODERATE"),
        (65.0001, "HIGH"),
        (85, "HIGH"),
        (85.0001, "SEVERE"),
        (100, "SEVERE"),
    ],
)
def test_risk_label_boundaries(score, expected):
    assert risk_label(score) == expected


@pytest.mark.parametrize("score", [-0.01, 100.01, math.nan, math.inf, -math.inf, None, "bad"])
def test_risk_label_rejects_invalid_scores(score):
    with pytest.raises(ValueError):
        risk_label(score)


def test_shared_thresholds_are_explicit():
    assert RISK_THRESHOLDS == {"moderate": 40.0, "high": 65.0, "severe": 85.0}


@pytest.mark.parametrize(
    "score, expected",
    [
        (40, "Low"),
        (40.01, "Moderate"),
        (65, "Moderate"),
        (65.01, "High"),
        (85, "High"),
        (85.01, "Severe"),
    ],
)
def test_risk_assessment_agent_uses_dashboard_bands(score, expected):
    result = RiskAssessmentAgent().run(score, 75)
    assert result["risk_level"] == expected
    assert "not a calibrated probability" in result["reason"]


def test_evacuation_agent_does_not_issue_a_decision():
    result = EvacuationPlanningAgent().run("Severe")
    assert result["evacuation_required"] is None
    assert result["decision_status"] == "NOT_ASSESSED"
    assert "does not determine" in result["decision_note"]


def test_communication_agent_only_generates_an_advisory():
    result = CommunicationAgent().run("Dehradun", "Severe")
    assert result["advisory_only"] is True
    assert "not an official warning" in result["sms_alert"]
    message = result["sms_alert"].lower()
    assert "not an official warning" in message
    assert "evacuate via" not in message
    assert "evacuate immediately" not in message
    assert "you should evacuate" not in message



def test_evacuation_agent_marks_routes_unverified():
    result = EvacuationPlanningAgent().run("Severe")
    assert result["route_status"] == "UNVERIFIED"
    assert "UNVERIFIED" in result["route_guidance"]
    assert "live official route source" in result["route_guidance"]
    assert any("UNVERIFIED" in item for item in result["action_plan"])


def test_communication_agent_warns_against_unverified_routes():
    result = CommunicationAgent().run("Dehradun", "Severe")
    for channel in ("sms_alert", "email_alert", "dashboard_alert"):
        assert "ROUTE INFORMATION: UNVERIFIED" in result[channel]
        assert "live official route source" in result[channel]

@pytest.mark.parametrize(
    "channel",
    ["sms_alert", "email_alert", "dashboard_alert"],
)
def test_all_communication_channels_are_non_directive_and_unverified(channel):
    result = CommunicationAgent().run("Dehradun", "Severe")
    message = result[channel].lower()

    assert result["advisory_only"] is True
    assert "not an official warning" in message
    assert "route information: unverified" in message
    assert "no live official route source is connected" in message
    assert "do not use model outputs to choose routes" in message
    assert "or decide whether to evacuate" in message

    assert "verified route" not in message
    assert "safe route" not in message
    assert "officially verified" not in message


def test_evacuation_action_plan_contains_only_non_directive_guidance():
    result = EvacuationPlanningAgent().run("Severe")

    assert result["evacuation_required"] is None
    assert result["decision_status"] == "NOT_ASSESSED"
    assert result["route_status"] == "UNVERIFIED"

    action_plan = " ".join(result["action_plan"]).lower()

    assert "check current official bulletins" in action_plan
    assert "follow instructions issued by competent local officials" in action_plan
    assert "route information: unverified" in action_plan

    assert "evacuate via" not in action_plan
    assert "take this route" not in action_plan
    assert "use this route" not in action_plan
    assert "evacuate immediately" not in action_plan


def test_evacuation_agent_never_makes_an_evacuation_decision():
    result = EvacuationPlanningAgent().run("Severe")

    assert result["evacuation_required"] is None
    assert result["decision_status"] == "NOT_ASSESSED"
    assert "does not determine whether or where anyone should evacuate" in (
        result["decision_note"]
    )
