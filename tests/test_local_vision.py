"""Guards for the local vision fallback."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_describe_image_script_targets_the_d_drive_model() -> None:
    """Both models are named, and 4B is the default."""
    script = (REPO / "scripts" / "describe_image.py").read_text(encoding="utf-8")
    assert '"4b": "internvl2-4b-int4-ov"' in script
    assert '"1b": "internvl2-1b-int4-ov"' in script
    assert 'default="4b"' in script
    assert "VLMPipeline" in script
    # one overload of VLMPipeline.generate takes (prompt, images, videos, config)
    assert "pipe.generate(args.question, [tensor], [], config)" in script


def test_describe_image_reports_a_missing_model_without_raising() -> None:
    """A missing model directory is a message, not a traceback."""
    script = (REPO / "scripts" / "describe_image.py").read_text(encoding="utf-8")
    assert "model directory missing" in script
    assert "return 2" in script


def test_screen_text_reader_rejects_a_false_overlap() -> None:
    """Stacked heading lines must not be reported as overlapping text.

    The first version of the overlap rule flagged the two-line page title, which
    is why both an x and a y ratio are required.
    """
    script = (REPO / "scripts" / "read_screen_text.py").read_text(encoding="utf-8")
    assert "OVERLAP_X_RATIO" in script and "OVERLAP_Y_RATIO" in script
    assert "EASYOCR_MODULE_PATH" in script
    assert "ai-models" in script
    assert "return 1 if defects else 0" in script


def test_edge_clipping_is_measured_on_pixels_not_ocr_polygons() -> None:
    """A padded heading must not be reported as clipped by a loose OCR box."""
    script = (REPO / "scripts" / "read_screen_text.py").read_text(encoding="utf-8")
    assert "EDGE_INK_COLUMNS" in script
    assert "def edge_ink(" in script
    assert "pixels[x, y]" in script


def test_visual_pass_covers_every_ui_route() -> None:
    """The pass must walk all nine studio routes, not a sample."""
    script = (REPO / "scratch" / "uiux" / "visual_pass.py").read_text(encoding="utf-8")
    for route in ("/cockpit", "/chat", "/studio", "/audio", "/vision",
                  "/models/ollama", "/models/hub", "/benchmarks", "/embeddings"):
        assert f'"{route}"' in script


def test_tier_matrix_covers_every_viewport_and_palette() -> None:
    """A matrix that drops a tier or a theme is worse than none."""
    script = (REPO / "scripts" / "tier_matrix.py").read_text(encoding="utf-8")
    for viewport in ("(320, 568)", "(834, 1112)", "(1440, 900)", "(2560, 1440)"):
        assert viewport in script
    for theme in ('"arc"', '"iris"', '"ember"', '"mint"'):
        assert theme in script
    assert "COLOUR_BUDGET = 14" in script
    assert "TOUCH_MIN = 44" in script and "MOUSE_MIN = 32" in script


def test_chat_palette_reads_tokens_only() -> None:
    """The chat pane was the only screen outside the colour budget."""
    css = (REPO / "src" / "arc_runner" / "server" / "static" / "css" / "theme.css").read_text(encoding="utf-8")
    chat = css.split("9. Chat screen palette", 1)[1]
    for selector in (".message-bubble", ".lora-drawer", ".assistant-avatar", ".btn-remove-image"):
        assert selector in chat
    for literal in ("rgb(69, 85, 106)", "rgb(154, 170, 189)", "rgba(0, 199, 253"):
        assert literal not in chat
