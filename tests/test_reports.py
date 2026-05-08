from heyso_ai_forge.reports import parse_report_directives


def test_decision_completed():
    text = "Some narrative\n\nDecision: COMPLETED\n"
    d = parse_report_directives(text)
    assert d.decision == "COMPLETED"


def test_decision_rejects_unknown_value():
    d = parse_report_directives("Decision: MAYBE\n")
    assert d.decision is None


def test_be_fe_required_booleans():
    text = "BE_REQUIRED: true\nFE_REQUIRED: false\n"
    d = parse_report_directives(text)
    assert d.be_required is True
    assert d.fe_required is False


def test_rework_targets_split():
    d = parse_report_directives("REWORK_REQUIRED: yes\nREWORK_TARGETS: be_dev, fe_dev\n")
    assert d.rework_required is True
    assert d.rework_targets == ["be_dev", "fe_dev"]


def test_first_match_wins():
    d = parse_report_directives("Decision: COMPLETED\nDecision: BLOCKED\n")
    assert d.decision == "COMPLETED"


def test_case_insensitive_keys_and_values():
    d = parse_report_directives("decision: blocked\nbe_required: NO\n")
    assert d.decision == "BLOCKED"
    assert d.be_required is False
