"""Colours and sizes for every operator surface, as Pydantic models.

Two mono palettes: black on pink, and pink on black. Each one drives
* the TUI stylesheet, through CSS variables ($bg, $fg, $gutter, ...);
* Textual's own theme, so built-in widget parts (scrollbars, cursors, borders,
  the footer) use the palette instead of Textual's default blues and greys;
* the web app, through /theme.css (web_css below).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from textual.app import App
from textual.theme import Theme as TextualTheme
from textual.widgets import Static

PaletteName = Literal["pink", "dark"]


class Palette(BaseModel):
    name: PaletteName
    dark: bool
    bg: str        # Page, panels and fields.
    fg: str        # Text, borders, scrollbar thumbs and selected fills.
    muted: str     # Disabled controls and hints.
    surface: str   # A quiet fill: read-only fields, rows that differ from defaults.
    subtle: str    # Hover.


PALETTES: dict[str, Palette] = {
    "pink": Palette(name="pink", dark=False, bg="#ffb6c1", fg="#000000", muted="#7a4a52",
                    surface="#ffc9d1", subtle="#f3a3b1"),
    "dark": Palette(name="dark", dark=True, bg="#000000", fg="#ffb6c1", muted="#a8737c",
                    surface="#170b0e", subtle="#2a1418"),
}


class Layout(BaseModel):
    gutter: int = 1                  # Space between neighbouring controls and cards.
    card_padding: int = 1            # Horizontal padding inside bordered cards.
    status_height: int = 1           # Status lines are one row; longer text is cut with an ellipsis.
    log_height: int = 12             # An expanded agent log.
    provider_min_width: int = 16     # Narrowest provider dropdown that still shows a name.
    button_min_width: int = 9
    two_column_min_width: int = 118  # Below this the Launch role cards stack in one column.
    main_width: str = "2fr"          # A page's main column beside a side column...
    side_width: str = "1fr"          # ...which takes the remaining third (Logs: running agents).


class Theme(BaseModel):
    palette: PaletteName = "pink"
    layout: Layout = Layout()

    def css_variables(self, palette: PaletteName | None = None) -> dict[str, str]:
        """``$name`` values for the stylesheet: palette names as-is, layout names hyphenated."""
        colours = PALETTES[palette or self.palette].model_dump(exclude={"name", "dark"})
        values = {name: str(value) for name, value in colours.items()}
        values.update({name.replace("_", "-"): str(value) for name, value in self.layout.model_dump().items()})
        return values


THEME = Theme()


def textual_name(palette: PaletteName) -> str:
    return f"dm-{palette}"


def textual_theme(palette: Palette) -> TextualTheme:
    """Textual's theme from a palette: every accent is the foreground, so the UI stays two-colour."""
    fg, bg = palette.fg, palette.bg
    return TextualTheme(
        name=textual_name(palette.name), dark=palette.dark,
        primary=fg, secondary=fg, accent=fg, warning=fg, error=fg, success=fg,
        foreground=fg, background=bg, surface=bg, panel=palette.surface, boost=palette.surface,
        variables={
            "scrollbar": fg, "scrollbar-hover": fg, "scrollbar-active": fg,
            "scrollbar-background": bg, "scrollbar-background-hover": bg, "scrollbar-background-active": bg,
            "scrollbar-corner-color": bg,
            "block-cursor-foreground": bg, "block-cursor-background": fg, "block-cursor-text-style": "bold",
            "block-cursor-blurred-foreground": fg, "block-cursor-blurred-background": palette.subtle,
            "block-hover-background": palette.subtle,
            "border": fg, "border-blurred": fg,
            "footer-foreground": fg, "footer-background": bg, "footer-key-foreground": bg,
            "footer-key-background": fg, "footer-description-foreground": fg,
            "footer-description-background": bg, "footer-item-background": bg,
            "input-cursor-background": fg, "input-cursor-foreground": bg,
            "input-selection-background": palette.subtle, "input-selection-foreground": fg,
        },
    )


def web_css() -> str:
    """The web app's palette variables (served as /theme.css), from the same palettes."""
    blocks = []
    for palette in PALETTES.values():
        selector = ":root" if palette.name == "pink" else f':root[data-theme="{palette.name}"]'
        blocks.append(
            f"{selector}{{--paper:{palette.bg};--ink:{palette.fg};--surface:{palette.surface};"
            f"--subtle:{palette.subtle};--select:{palette.fg};--selected:{palette.bg};--rule:{palette.fg};"
            f"--muted:{palette.muted};color-scheme:{'dark' if palette.dark else 'light'}}}")
    blocks.append("*{scrollbar-color:var(--ink) var(--paper)}")
    return "\n".join(blocks) + "\n"


class ThemedApp(App):
    """Registers both palettes as Textual themes and serves the stylesheet's variables."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for palette in PALETTES.values():
            self.register_theme(textual_theme(palette))
        self.theme = textual_name(_configured_palette())

    @property
    def palette(self) -> PaletteName:
        name = self.theme.removeprefix("dm-")
        return name if name in PALETTES else THEME.palette

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **THEME.css_variables(self.palette)}

    def action_toggle_theme(self) -> None:
        names = list(PALETTES)
        self.theme = textual_name(names[(names.index(self.palette) + 1) % len(names)])


class ThemeToggle(Static):
    """Top-right palette switch: an empty box on the light palette, a filled box on the dark one."""

    GLYPHS = {False: "□", True: "■"}

    def on_mount(self) -> None:
        self.tooltip = "Toggle light/dark (ctrl+t)"
        self._show()
        self.app.theme_changed_signal.subscribe(self, lambda _theme: self._show())

    def _show(self) -> None:
        self.update(self.GLYPHS[PALETTES[self.app.palette].dark])

    def on_click(self) -> None:
        self.app.action_toggle_theme()


def _configured_palette() -> PaletteName:
    try:
        from bot_config import config
        return config.tui.theme
    except Exception:
        return THEME.palette
