"""Neutral professional palette. Matches a proctoring product feel rather than
the coral-on-black used in other portfolio projects.

Palette:
  Primary   #1E3A5F   deep navy - for buttons, links, headers
  Secondary #4A6FA5   mid blue  - for accents, badges
  Accent    #E63946   red       - only for confirmed cheating / high-severity signals
  Warning   #F4A261   amber     - reviewer-flagged, pending
  Success   #2A9D8F   teal      - confirmed innocent / dismissed
  Neutral   #F1F3F5   pale gray - card backgrounds
  Text      #212529   near-black
  Muted     #6C757D   dark gray - labels, secondary text
"""

PRIMARY = "#1E3A5F"
SECONDARY = "#4A6FA5"
ACCENT = "#E63946"
WARNING = "#F4A261"
SUCCESS = "#2A9D8F"
NEUTRAL = "#F1F3F5"
TEXT = "#212529"
MUTED = "#6C757D"
BORDER = "#DEE2E6"


def severity_color(peak_score: float) -> str:
    """Map an event peak score to a semantic color."""
    if peak_score >= 0.75:
        return ACCENT
    if peak_score >= 0.50:
        return WARNING
    return SECONDARY


def contributing_signal_color(signal: str) -> str:
    """Consistent color per signal type across the dashboard."""
    return {
        "attention": "#4A6FA5",
        "phone":     "#E63946",
        "book":      "#F4A261",
        "multi_face": "#8E44AD",
        "no_face":   "#6C757D",
        "attention_or_flag": "#4A6FA5",
        "phone_detected": "#E63946",
        "book_detected": "#F4A261",
        "multiple_faces": "#8E44AD",
    }.get(signal, MUTED)
