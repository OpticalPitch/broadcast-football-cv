"""B8: the brand theme of the rendered pages (bfcv.render.theme)."""

from __future__ import annotations

from bfcv.render.theme import DARK, LIGHT, base_css, font_css, logo_svg


def test_themes_carry_the_brand_and_team_colours() -> None:
    assert (DARK.background, DARK.text, DARK.accent) == ("#100f16", "#f2f2f2", "#067f38")
    assert LIGHT.text == "#100f16" and LIGHT.accent == "#067f38"
    assert DARK.team == {"A": "#E69F00", "B": "#56B4E9"}
    assert LIGHT.team == {"A": "#B86E00", "B": "#0072B2"}


def test_css_is_self_contained_and_embeds_both_fonts() -> None:
    css = font_css() + base_css(DARK) + base_css(LIGHT)
    assert "http" not in css
    assert css.count("@font-face") == 2 and "font/woff2" in css
    assert "Saira" in css and "Manrope" in css and "A4 landscape" in css


def test_logos_are_inline_svg() -> None:
    assert logo_svg(DARK).lstrip().startswith("<svg")
    assert "#067f38" in logo_svg(LIGHT).lower()
