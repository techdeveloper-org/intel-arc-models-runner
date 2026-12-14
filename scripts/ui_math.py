"""UI mathematics for the Arc Runner studio.

Every number the chrome uses is derived here, never guessed. The derivations
follow the library's `ui-ux-mathematics-engineer` formulas:

- modular type scale        f_n = f_base * ratio**n
- optimal line height       lh = 1 + 0.5 / sqrt(size / 16)
- WCAG 2.1 contrast         CR = (Y_light + 0.05) / (Y_dark + 0.05)
- APCA perceptual contrast  Lc = (Y_bg**0.57 - Y_text**0.56) * 1.14 * 100 (light on dark)
- Fitts index of difficulty ID = log2(2D / W)
- Hick decision time        RT = 150ms * log2(n + 1)
- hierarchy weight ratio    (headline / body) ** 2

Run ``python scripts/ui_math.py`` to print the current chrome spec.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

BASE_SIZE = 16.0
RATIO = 1.25


def modular_scale(base: float = BASE_SIZE, ratio: float = RATIO, steps: Iterable[int] = range(-2, 5)) -> dict[int, float]:
    """Return the modular type scale f_n = base * ratio**n for the given steps."""
    return {n: round(base * ratio**n, 2) for n in steps}


def line_height(size: float) -> float:
    """Return the optimal line-height multiplier for a font size in px."""
    return round(1 + 0.5 / math.sqrt(size / BASE_SIZE), 3)


def heading_line_height(size: float) -> float:
    """Return the display/heading line-height multiplier for a font size in px."""
    if size >= 28:
        return 1.15
    if size >= 20:
        return 1.25
    return 1.35


def fluid_clamp(min_px: float, max_px: float, min_vw: int = 320, max_vw: int = 1440) -> str:
    """Return a CSS clamp() expression interpolating min_px at min_vw to max_px at max_vw."""
    slope = (max_px - min_px) / (max_vw - min_vw)
    intercept = min_px - slope * min_vw
    return f"clamp({min_px:.2f}px, {intercept:.2f}px + {slope * 100:.3f}vw, {max_px:.2f}px)"


def srgb_to_linear(channel: float) -> float:
    """Linearise one sRGB channel in [0, 1]."""
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: Sequence[int]) -> float:
    """Return WCAG relative luminance for an sRGB triple in 0-255."""
    r, g, b = (srgb_to_linear(c / 255) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg: Sequence[int], bg: Sequence[int]) -> float:
    """Return the WCAG 2.1 contrast ratio between two sRGB triples."""
    a, b = relative_luminance(fg), relative_luminance(bg)
    light, dark = max(a, b), min(a, b)
    return round((light + 0.05) / (dark + 0.05), 2)


def apca_lc(fg: Sequence[int], bg: Sequence[int]) -> float:
    """Return APCA Lc for light text on a dark background (studio polarity)."""
    y_text = relative_luminance(fg)
    y_bg = relative_luminance(bg)
    sapc = (y_bg**0.57 - y_text**0.56) * 1.14
    return round(abs(sapc) * 100, 1)


def fitts_id(distance_px: float, width_px: float) -> float:
    """Return Fitts's index of difficulty in bits for a pointing task."""
    return round(math.log2(2 * distance_px / width_px), 2)


def hick_rt(options: int, bits_ms: float = 150.0) -> float:
    """Return Hick's law decision time in milliseconds for n options."""
    return round(bits_ms * math.log2(options + 1), 1)


def hierarchy_ratio(headline_px: float, body_px: float = BASE_SIZE) -> float:
    """Return the perceived visual-weight ratio of a headline over body text."""
    return round((headline_px / body_px) ** 2, 2)


def chrome_spec() -> dict[str, object]:
    """Return the full computed spec for the application chrome."""
    scale = modular_scale()
    title = scale[3]
    subtitle = scale[0]
    nav = scale[-1]
    micro = scale[-2]
    return {
        "scale": scale,
        "type": {
            "eyebrow": {"size": micro, "tracking_em": 0.12, "line_height": line_height(micro)},
            "nav": {"size": nav, "tracking_em": 0.0, "line_height": line_height(nav)},
            "body": {"size": subtitle, "tracking_em": 0.0, "line_height": line_height(subtitle)},
            "title": {"size": title, "tracking_em": -0.035, "line_height": heading_line_height(title)},
        },
        "hierarchy_weight_ratio": hierarchy_ratio(title, subtitle),
        "fitts": {
            "nav_target_px": 40,
            "id_at_600px": fitts_id(600, 40),
            "id_at_600px_legacy_24": fitts_id(600, 24),
        },
        "hick": {"nav_items": 9, "rt_ms": hick_rt(9)},
        "gestalt": {"nav_gap_px": 4, "group_gap_px": 24, "proximity_ratio": 6.0},
    }


def main() -> None:
    """Print the derived chrome spec as a readable table."""
    spec = chrome_spec()
    print("modular scale (base 16, Major Third 1.25):")
    for n, size in spec["scale"].items():  # type: ignore[union-attr]
        print(f"  n={n:+d}  {size:>6.2f}px")
    print("\nchrome typography:")
    for role, values in spec["type"].items():  # type: ignore[union-attr]
        print(
            f"  {role:8} size={values['size']:>6.2f}px  lh={values['line_height']:.3f}  tracking={values['tracking_em']}em"
        )
    print(f"\nhierarchy weight ratio: {spec['hierarchy_weight_ratio']} (target 3-5)")
    print(f"fitts: {spec['fitts']}")
    print(f"hick:  {spec['hick']}")
    print(f"gestalt proximity: {spec['gestalt']}")
    print("\nfluid body: " + fluid_clamp(14.0, 16.0))


if __name__ == "__main__":
    main()


def oklch_to_srgb(lightness: float, chroma: float, hue_deg: float) -> tuple[int, int, int]:
    """Convert OKLCH to an sRGB triple in 0-255 (Ottosson's matrices, clipped)."""
    h = math.radians(hue_deg)
    a, b = chroma * math.cos(h), chroma * math.sin(h)
    l_ = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_ = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_ = lightness - 0.0894841775 * a - 1.2914855480 * b
    l3, m3, s3 = l_**3, m_**3, s_**3
    lin = (
        +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
        -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
        -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
    )
    out = []
    for c in lin:
        c = max(0.0, min(1.0, c))
        gamma = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        out.append(round(max(0.0, min(1.0, gamma)) * 255))
    return tuple(out)  # type: ignore[return-value]


def find_lightness_for_apca(target_lc: float, chroma: float, hue_deg: float, bg_oklch: tuple[float, float, float]) -> float:
    """Return the smallest OKLCH lightness whose text colour reaches target APCA Lc."""
    bg = oklch_to_srgb(*bg_oklch)
    lo, hi = bg_oklch[0], 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if apca_lc(oklch_to_srgb(mid, chroma, hue_deg), bg) >= target_lc:
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def main_contrast_probe() -> None:
    """Report the lightness needed for each chrome text role on the canvas."""
    canvas = (0.122, 0.006, 265)
    for role, chroma in (("muted text", 0.018), ("secondary text", 0.016)):
        l = find_lightness_for_apca(60.0, chroma, 258, canvas)
        rgb = oklch_to_srgb(l, chroma, 258)
        print(f"{role}: L={l} -> rgb{rgb}  Lc={apca_lc(rgb, oklch_to_srgb(*canvas))}")


def card_spec() -> dict[str, object]:
    """Return the derived anatomy of the content card.

    Gestalt proximity requires inner padding to exceed the outer gap between
    cards, and the elevation ladder follows design-tokens-core M3 (umbra +
    penumbra + ambient) instead of a single blur.
    """
    scale = modular_scale()
    title = scale[1]
    body = scale[0]
    eyebrow = scale[-2]
    padding = 16.0
    grid_gap = 12.0
    return {
        "padding_px": padding,
        "radius_px": 12,
        "grid_gap_px": grid_gap,
        "proximity_ratio": round(padding / grid_gap, 2),
        "title_size": title,
        "body_size": body,
        "eyebrow_size": eyebrow,
        "title_weight_ratio": round((title / body) ** 2, 2),
        "header_gap_px": 16.0,
        "elevation": {"rest": "elevation-1", "hover": "elevation-2"},
        "motion_ms": {"rest_to_hover": 180},
    }


def main_cards() -> None:
    """Print the derived card anatomy."""
    spec = card_spec()
    print("\ncard anatomy:")
    for key, value in spec.items():
        print(f"  {key:20} {value}")
