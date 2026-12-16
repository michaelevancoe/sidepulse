"""Unit tests for cross-platform hex normalization, HSV, and color editing helpers."""
from __future__ import annotations

import json
import pytest

from sidepulse.color_editing import (
    extract_program_hex_colors,
    find_program_hex_spans,
    hex_to_hsv,
    hex_to_rgb,
    insert_or_replace_program_hex_color,
    normalize_hex_input,
    program_color_at_index,
    replace_fallback_hex_color,
    replace_program_hex_color,
    replace_program_hex_spans,
    rgb_to_hex,
    update_families_json_palette_color,
)


def test_normalize_hex_input_and_rgb_roundtrip():
    assert normalize_hex_input("#9000ff") == "#9000FF"
    assert normalize_hex_input("  9000ff  ") == "#9000FF"
    assert normalize_hex_input("#00FF00") == "#00FF00"
    for bad in (None, 123, "", "#", "#12345", "#1234567", "#GGGGGG", "purple"):
        assert normalize_hex_input(bad) is None

    assert hex_to_rgb("9000ff") == (144, 0, 255)
    assert rgb_to_hex(144, 0, 255) == "#9000FF"
    assert rgb_to_hex(-10, 255.4, 999) == "#00FFff".upper()
    with pytest.raises(ValueError):
        hex_to_rgb("not-hex")


def test_hex_to_hsv_for_truer_purple_red_and_green():
    hue_primary, sat_primary, val_primary = hex_to_hsv("#9000FF")
    assert 270.0 <= hue_primary <= 280.0
    assert sat_primary == pytest.approx(1.0)
    assert val_primary == pytest.approx(1.0)

    hue_dim, sat_dim, val_dim = hex_to_hsv("#5A009F")
    assert 270.0 <= hue_dim <= 280.0
    assert sat_dim == pytest.approx(1.0)
    assert val_dim == pytest.approx(159 / 255.0)

    assert hex_to_hsv("#FF0000") == pytest.approx((0.0, 1.0, 1.0))
    assert hex_to_hsv("#00FF00") == pytest.approx((120.0, 1.0, 1.0))


def test_find_and_extract_program_hex_colors_skips_comments_and_non_tokens():
    program = "\n".join(
        [
            "# comment with #112233",
            "// another #445566",
            "; semicolon comment #778899",
            "   #",
            "2:#5a009f 3:#9000ff 4:#9000FF 5:#5A009F 2s ease",
            "0:#1234567 #ABCDEF",
            "repeat",
        ]
    )
    assert extract_program_hex_colors(program) == [
        ("#5A009F", 2),
        ("#9000FF", 2),
        ("#ABCDEF", 1),
    ]
    spans = find_program_hex_spans(program)
    assert [color for _, _, color in spans] == [
        "#5A009F",
        "#9000FF",
        "#9000FF",
        "#5A009F",
        "#ABCDEF",
    ]
    for start, end, color in spans:
        assert program[start:end].upper() == color
        assert program_color_at_index(program, start) == color
        assert program_color_at_index(program, end) == color
    assert program_color_at_index(program, 0) is None


def test_replace_program_hex_spans_preserves_other_slot_during_collision():
    program = "off 2s\n2:#5A009F 3:#9000FF 4:#9000FF 5:#5A009F 2s ease\nrepeat\n"
    bright_spans = [
        (start, end)
        for start, end, color in find_program_hex_spans(program)
        if color == "#9000FF"
    ]
    # Simulate dragging the bright slot onto #5A009F and then onward to #00E5FF.
    mid_program = replace_program_hex_spans(program, bright_spans, "#5A009F")
    assert mid_program == "off 2s\n2:#5A009F 3:#5A009F 4:#5A009F 5:#5A009F 2s ease\nrepeat\n"
    after_program = replace_program_hex_spans(mid_program, bright_spans, "#00E5FF")
    assert after_program == "off 2s\n2:#5A009F 3:#00E5FF 4:#00E5FF 5:#5A009F 2s ease\nrepeat\n"


def test_replace_program_hex_color_skips_comment_lines():
    program = "# keep #9000FF\n0:#9000FF 1s pulse\nrepeat"
    assert replace_program_hex_color(program, "9000ff", "#11AA22") == (
        "# keep #9000FF\n0:#11AA22 1s pulse\nrepeat"
    )
    with pytest.raises(ValueError):
        replace_program_hex_color(program, "bad", "#11AA22")
    with pytest.raises(ValueError):
        replace_program_hex_spans(program, [(0, 10)], "bad")
    with pytest.raises(ValueError):
        replace_program_hex_spans(program, [(10, 5)], "#11AA22")


def test_insert_or_replace_program_hex_color():
    assert insert_or_replace_program_hex_color("", "9000ff") == ("#9000FF", (0, 7))
    assert insert_or_replace_program_hex_color("off 1s", "#00FF00") == (
        "off 1s\n#00FF00",
        (7, 7),
    )
    assert insert_or_replace_program_hex_color("off 1s", "#00FF00", (0, 0)) == (
        "#00FF00\noff 1s",
        (0, 7),
    )
    assert insert_or_replace_program_hex_color("0:#FF00FF 1s", "#9000FF", (4, 0)) == (
        "0:#9000FF 1s",
        (2, 7),
    )
    assert insert_or_replace_program_hex_color("0: 1s", "#9000FF", (2, 0)) == (
        "0:#9000FF 1s",
        (2, 7),
    )


def test_replace_fallback_hex_color():
    assert replace_fallback_hex_color("#00E5FF", "9000ff") == "#9000FF"
    assert replace_fallback_hex_color("#00E5FF, #FFFFFF", "#FF0000", index=0) == (
        "#FF0000, #FFFFFF"
    )
    assert replace_fallback_hex_color("#00E5FF, #FFFFFF", "#00FF00", index=1) == (
        "#00E5FF, #00FF00"
    )
    assert replace_fallback_hex_color("", "#123456") == "#123456"
    with pytest.raises(ValueError):
        replace_fallback_hex_color("#00E5FF", "bad")


def test_update_families_json_palette_color():
    raw = json.dumps(
        [
            {"id": "claude", "name": "Claude", "matches": ["claude"], "palette": ["#D97757", "#FAF9F5"]},
            {"id": "gemini", "name": "Gemini", "matches": ["gemini"], "palette": "#3186FF #FC413D"},
        ]
    )
    updated = json.loads(update_families_json_palette_color(raw, 0, 1, "9000ff"))
    assert updated[0]["palette"] == ["#D97757", "#9000FF"]

    appended = json.loads(update_families_json_palette_color(raw, 1, None, "#00ff00"))
    assert appended[1]["palette"] == ["#3186FF", "#FC413D", "#00FF00"]

    with pytest.raises(ValueError):
        update_families_json_palette_color(raw, 5, 0, "#00FF00")
    with pytest.raises(ValueError):
        update_families_json_palette_color(raw, 0, 9, "#00FF00")
    with pytest.raises(ValueError):
        update_families_json_palette_color(raw, 0, 0, "nope")
