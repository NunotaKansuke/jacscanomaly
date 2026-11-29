"""Translate Finder configuration into a shared parallax fitter."""
from dataclasses import replace

import numpy as np

from singlelensfitter.host_fitting import NESTED_RHO
from .fitters import FSPLParallaxFitter, PSPLParallaxFitter
from singlelensfitter.parallax_backend import (
    TimeSpec, Ephemeris, ParallaxDiagnostics, ParallaxEvaluator, _ParallaxFitter,
    _profile_fluxes, parse_vbm_satellite_table, load_vbm_satellite_ephemeris,
    load_cartesian_ephemeris, default_earth_ephemeris, default_espl_table_path,
    parallax_effect_score,
)


def parallax_fitter_from_config(config, *, finite_source: bool, geometry: str, tref: float):
    """Build the parallax fitter described by a ``FinderConfig``.

    ``geometry`` is ``"annual"`` or ``"space"``; ``config.tref`` overrides
    ``tref`` when set.  Space parallax requires ``config.satellite_ephemeris_path``.
    """
    convention = str(getattr(config, "parallax_observer_convention", "earth_geocentric_offset"))
    if convention not in {"earth_geocentric_offset", "heliocentric_observer", "gulls"}:
        raise ValueError(f"Unsupported parallax_observer_convention={convention!r}.")
    if config.ra_deg is None or config.dec_deg is None:
        raise ValueError("parallax fitting requires ra_deg and dec_deg.")
    time_spec = TimeSpec(
        scale=str(getattr(config, "parallax_time_scale", "jd")),
        offset=float(getattr(config, "parallax_time_offset", 0.0)),
    )
    extrapolation = str(getattr(config, "parallax_extrapolation", "reject"))
    earth = getattr(config, "parallax_earth_ephemeris", None)
    if earth is None:
        earth = default_earth_ephemeris(time_spec=time_spec)
    if getattr(earth, "extrapolation", extrapolation) != extrapolation:
        earth = replace(earth, extrapolation=extrapolation)

    observer = reference = None
    if geometry == "space":
        path = getattr(config, "satellite_ephemeris_path", None)
        if path is None:
            raise ValueError("space parallax requires satellite_ephemeris_path.")
        satellite = load_vbm_satellite_ephemeris(path, time_spec=time_spec, extrapolation=extrapolation)
        if convention == "earth_geocentric_offset":
            observer = satellite
        else:
            observer = getattr(config, "parallax_observer_ephemeris", None)
            reference = getattr(config, "parallax_reference_ephemeris", None)
            if observer is None:
                # RTModel/GULLS satellite tables are Earth-relative perturbations.
                # Build a complete observer orbit explicitly at the table times.
                earth_r = np.column_stack([np.interp(satellite.time, earth.time, earth.position_au[:, j]) for j in range(3)])
                observer = Ephemeris(satellite.time, earth_r + satellite.position_au, origin="explicit_reference", time_spec=time_spec)
            if reference is None:
                reference = earth
    elif geometry != "annual":
        raise ValueError(f"Unknown parallax geometry {geometry!r}.")

    cls = FSPLParallaxFitter if finite_source else PSPLParallaxFitter
    return cls(
        float(config.ra_deg),
        float(config.dec_deg),
        float(config.tref if config.tref is not None else tref),
        geometry=geometry,
        observer_convention=convention,
        time_spec=time_spec,
        earth_ephemeris=earth,
        satellite_or_observer_ephemeris=observer,
        reference_ephemeris=reference,
        maxiter=int(getattr(config, "fitter_maxiter", 1000)),
        tol=float(getattr(config, "fitter_tol", 1.0e-6)),
        max_piE=float(config.max_piE),
        parallax_prior_sigma=config.parallax_prior_sigma,
    )


__all__ = [
    "TimeSpec", "Ephemeris", "ParallaxDiagnostics", "ParallaxEvaluator",
    "PSPLParallaxFitter", "FSPLParallaxFitter", "parallax_fitter_from_config",
    "parse_vbm_satellite_table", "load_vbm_satellite_ephemeris", "load_cartesian_ephemeris", "default_earth_ephemeris", "default_espl_table_path",
    "parallax_effect_score",
]
