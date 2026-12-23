r"""Names, units and colormaps of the variables and of the metrics, shared by every project."""

__all__ = [
    "ERROR",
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
    cmap: Colormap | str
    signed: bool = False


# fmt: off
#
# ----- Variables of the ocean (physics, then biogeochemistry) and of the atmosphere, by name
#
VARIABLES = {
    "wind_stress_x"      : Variable("Downward X-Stress",    r"N\,m^{-2}",     cm.BrBG_r,     True),
    "wind_stress_y"      : Variable("Downward Y-Stress",    r"N\,m^{-2}",     cm.BrBG_r,     True),
    "sea_surface_height" : Variable("Sea Surface Height",   r"m",             cmo.diff,      True),
    "velocity_x"         : Variable("X-Velocity",           r"m\,s^{-1}",     cm.coolwarm,   True),
    "velocity_y"         : Variable("Y-Velocity",           r"m\,s^{-1}",     cm.coolwarm,   True),
    "temperature"        : Variable("Temperature",          r"^\circ C",      cmo.thermal),
    "salinity"           : Variable("Salinity",             r"PSU",           cmo.amp),
    "chlorophyll"        : Variable("Chlorophyll",          r"mg\,m^{-3}",    cmo.algae),
    "oxygen"             : Variable("Oxygen",               r"mmol\,m^{-3}",  cmo.haline),
    "light"              : Variable("Radiation",            r"W\,m^{-2}",     cmo.solar),
    "phosphate"          : Variable("Phosphate",            r"mmol\,m^{-3}",  cmo.rain),
    "silicate"           : Variable("Silicic Acid",         r"mmol\,m^{-3}",  cmo.rain),
    "nitrate"            : Variable("Nitrate",              r"mmol\,m^{-3}",  cmo.rain),
    "air_temperature"    : Variable("Air Temperature",      r"^\circ C",      cmo.thermal),
    "wind_x"             : Variable("X-Wind",               r"m\,s^{-1}",     cm.PuOr_r,     True),
    "wind_y"             : Variable("Y-Wind",               r"m\,s^{-1}",     cm.PuOr_r,     True),
    "wind_speed"         : Variable("Wind Speed",           r"m\,s^{-1}",     cmo.speed),
    "shortwave"          : Variable("Shortwave Radiation",  r"W\,m^{-2}",     cmo.solar),
    "longwave"           : Variable("Longwave Radiation",   r"W\,m^{-2}",     cm.magma),
}

# Light for a null metric and a ratio of 1, darker away from them, with the label of each metric
METRICS = {
    "skill"  : (cm.Reds,    r"Skill ($\downarrow$)"),
    "spread" : (cm.Oranges, r"Spread ($\downarrow$)"),
    "ratio"  : (cm.RdBu,    r"Spread-Skill Ratio"),
    "crps"   : (cm.Purples, r"CRPS ($\downarrow$)"),
}

# Signed differences (errors, increments), white at zero
ERROR = cm.RdBu_r
# fmt: on


def describe(
    name: str,
) -> Variable:
    r"""Describe a variable by its name, which must be known: add a new one to `VARIABLES` first.

    Arguments:
        name : Translated name of the variable, e.g. "temperature".

    Returns:
        variable : Label, unit and colormap of the variable.

    Example:
        >>> describe("temperature").label
        'Temperature'
        >>> VARIABLES["tracer"] = Variable("Tracer", r"mol\,m^{-3}", "viridis")
        >>> describe("tracer").label
        'Tracer'
    """
    if name not in VARIABLES:
        raise KeyError(
            f"ERROR - Unknown variable '{name}', describe it first, e.g. "
            f'VARIABLES["{name}"] = Variable("Label", "unit", "viridis").'
        )

    return VARIABLES[name]


def title(
    name: str,
    unit: bool = True,
    power: int = 0,
) -> str:
    r"""Write the title of a variable, its unit being between upright brackets.

    Arguments:
        name  : Translated name of the variable, e.g. "temperature".
        unit  : Whether to write the unit, `[-]` standing for a quantity without unit.
        power : Power of ten of the unit, e.g. -3 for [10^-3 m].

    Returns:
        title : Label of the variable followed by its unit.

    Example:
        >>> title("temperature")
        'Temperature $[\\mathrm{^\\circ C}]$'
        >>> title("sea_surface_height", power=-3)
        'Sea Surface Height $[10^{-3}\\,\\mathrm{m}]$'
    """
    variable = describe(name)
    if not unit:
        return f"{variable.label} $[-]$"

    scale = f"10^{{{power}}}" if power != 0 else ""
    symbol = f"\\mathrm{{{variable.unit}}}" if variable.unit else ""
    units = "\\,".join(u for u in (scale, symbol) if u)

    return f"{variable.label} $[{units}]$" if units else variable.label
