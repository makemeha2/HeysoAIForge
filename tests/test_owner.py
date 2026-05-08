from heyso_ai_forge.owner import extract_owner_directives


def test_no_owner_block():
    assert extract_owner_directives("just some plan\n## Goals\n- a") == ""


def test_inline_owner_line():
    out = extract_owner_directives("Owner: 절대로 DB 스키마 변경 금지\n그 외 내용")
    assert "DB 스키마 변경 금지" in out


def test_owner_heading_block_until_next_heading():
    text = (
        "# Plan\n"
        "## 👤 Owner\n"
        "- 1번 우선\n"
        "- 2번 우선\n"
        "## Other\n"
        "- 무시\n"
    )
    out = extract_owner_directives(text)
    assert "1번 우선" in out
    assert "2번 우선" in out
    assert "무시" not in out


def test_emoji_inline_marker():
    out = extract_owner_directives("👤 Owner: 보안검토 필수")
    assert "보안검토 필수" in out
