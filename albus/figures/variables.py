r"""Names, units and colormaps of the variables of the ocean, shared by every project."""

__all__ = [
    "METRICS",
    "VARIABLES",
    "Variable",
    "describe",
    "title",
]

import cmocean.cm as cmo
import matplotlib.cm as cm

from matplotlib.colors import Colormap
from typing import NamedTuple


class Variable(NamedTuple):
    r"""Creates the description of a variable: its label, unit, colormap and sign.

    Arguments:
        label  : Name shown in the titles, e.g. "Temperature".
        unit   : Unit in mathtext, without brackets, e.g. "^\circ C" (empty if unknown).
        cmap   : Colormap of the fields of the variable.
        signed : Whether the field has a meaningful zero, its colors being then centered on it.
    """

    label: str
    unit: str
    cmap: Colormap
    signed: bool = False


# fmt: off
#
# ----- Variables of the ocean (physics, then biogeochemistry), by their translated names
#
VARIABLES = {
    "wind_stress_x"      : Variable("Downward X-Stress",    r"N\,m^{-2}",       cm.BrBG_r,     True),
    "wind_stress_y"      : Variable("Downward Y-Stress",    r"N\,m^{-2}",       cm.BrBG_r,     True),
    "sea_surface_height" : Variable("Sea Surface Height",   r"m",               cmo.diff,      True),
    "velocity_x"         : Variable("X-Velocity",           r"m\,s^{-1}",       cm.coolwarm,   True),
    "velocity_y"         : Variable("Y-Velocity",           r"m\,s^{-1}",       cm.coolwarm,   True),
    "temperature"        : Variable("Temperature",          r"^\circ C",        cmo.thermal),
    "salinity"           : Variable("Salinity",             r"PSU",             cmo.amp),
    "chlorophyll"        : Variable("Chlorophyll",          r"mg\,m^{-3}",      cmo.algae),
    "oxygen"             : Variable("Oxygen",               r"mmol\,m^{-3}",    cmo.haline),
    "light"              : Variable("Radiation",            r"W\,m^{-2}",       cmo.solar),
    "phosphate"          : Variable("Phosphate",            r"mmol\,m^{-3}",    cmo.rain),
    "silicate"           : Variable("Silicic Acid",         r"mmol\,m^{-3}",    cmo.rain),
    "nitrate"            : Variable("Nitrate",              r"mmol\,m^{-3}",    cmo.rain),
}

# Light for a null skill or spread and for a ratio of 1, darker away from them, with the label of each metric
METRICS = {
    "skill"  : (cm.Reds,    r"Skill ($\downarrow$)"),
    "spread" : (cm.Oranges, r"Spread ($\downarrow$)"),
    "ratio"  : (cm.RdBu,    r"Spread-Skill Ratio"),
}
# fmt: on


def describe(name: str) -> Variable:
    r"""Describe a variable by its name, with a generic description when it is unknown.

    Arguments:
        name : Translated name of the variable, e.g. "temperature".

    Returns:
        variable : Label, unit and colormap of the variable.

    Example:
        >>> describe("temperature").label
        'Temperature'
        >>> describe("my_tracer").label
        'My tracer'
    """
    return VARIABLES.get(name) or Variable(name.replace("_", " ").capitalize(), "", cm.viridis)


def title(
    name: str,
    unit: bool = True,
) -> str:
    r"""Write the title of a variable, its unit being between upright brackets.

    Arguments:
        name : Translated name of the variable, e.g. "temperature".
        unit : Whether to write the unit, `[-]` standing for a quantity without unit.

    Returns:
        title : Label of the variable followed by its unit.

    Example:
        >>> title("temperature")
        'Temperature $[\\mathrm{^\\circ C}]$'
    """
    variable = describe(name)
    if not unit:
        return f"{variable.label} $[-]$"

    return f"{variable.label} $[\\mathrm{{{variable.unit}}}]$" if variable.unit else variable.label
