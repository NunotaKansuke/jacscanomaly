"""Physical residual detectors for finite-source and parallax effects.

The detectors in this module are deliberately cheaper than a nonlinear
single-lens fit.  They operate on a PSPL fit, remove the local PSPL nuisance
subspace, and then measure how much of the remaining standardized residual can
be explained by a physical tangent or template.

The public functions accept NumPy-like arrays wherever possible.  The default
survey detector uses analytic NumPy tangents and VBMicrolensing's native FSPL
backend, avoiding event-shape JAX compilation.  The microjax FSPL backend is
available explicitly for cross-validation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .magnification import ESPL_MAX_RHO
from .signal_scale import (
    ObservedSignalScale,
    measure_observed_magnification_fwhm,
    measure_observed_signal_scale,
)


def _json_safe(value):
    """Recursively convert detector diagnostics to JSON-native values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class ProjectionDiagnostics:
    """Numerical diagnostics for a nuisance-subspace projection."""

    n_points: int
    n_parameters: int
    effective_rank: int
    condition_number: float
    singular_values: tuple[float, ...]


@dataclass(frozen=True)
class EffectMorphologyConfig:
    """Fast, model-independent morphology thresholds.

    The values are deliberately dimensionless where possible.  They are a
    provisional RMDC/F146 calibration, not a replacement for the physical
    score-test thresholds: ``residual_sigma`` is the residual floor used to
    form morphology weights, ``fspl_short_days`` controls the short PSPL
    brightening branch, and the parallax length scale is in the input time
    unit (days for the normal RMDC contract).

    This configuration only controls the cheap pre-score.  It does not alter
    the existing ``EffectCandidate.score`` (the projected ``Delta chi2``).
    """

    residual_sigma: float = 2.5
    model_low_quantile: float = 0.10
    model_high_quantile: float = 0.90
    residual_low_quantile: float = 0.10
    residual_high_quantile: float = 0.90
    profile_bins: int = 96

    # The weak-parallax branch aggregates signed residuals in time blocks.
    # These thresholds are applied to the block-level excess significance,
    # not to individual data points, so a low-amplitude signal can accumulate
    # over many observations without making isolated noise look broad.
    # A block statistic has an approximately chi-square null distribution;
    # require a modest global excess before broad support contributes.
    parallax_block_evidence_soft: float = 2.0
    parallax_block_evidence_hard: float = 4.0
    parallax_block_effective_bins_soft: float = 1.5
    parallax_block_effective_bins_hard: float = 4.0
    parallax_block_clip_sigma: float = 5.0

    # The duration policy is deliberately a *probe* policy, not a detection
    # claim.  Every light curve with a directly short brightening should get
    # the cheap FSPL model comparison; a successful physical fit still has to
    # pass the conservative router.  Three days is the RMDC working boundary
    # chosen from the short-event calibration, with a small shoulder for a
    # cadence-limited FWHM estimate.
    fspl_short_days: float = 3.0
    fspl_short_days_soft: float = 5.0
    # Kept as a diagnostic threshold for downstream calibration.  It is not
    # used as the primary FSPL shortness score.
    fspl_short_ratio: float = 0.25
    fspl_short_ratio_soft: float = 0.60
    fspl_shape_sigma: float = 2.5

    # Conversely, a clearly long brightening should get a parallax probe even
    # when a seasonal gap hides t0.  The 30--50 d shoulder avoids making the
    # boundary brittle.  Residual morphology is reserved for the interval
    # between the short- and long-duration branches.
    parallax_long_days_soft: float = 30.0
    parallax_long_days: float = 50.0
    parallax_broad_days_soft: float = 7.0
    parallax_broad_days: float = 20.0
    parallax_broad_ratio_soft: float = 0.15
    parallax_broad_ratio: float = 0.45
    # A residual whose width is comparable to the observed main-event FWHM
    # can be a parallax-shaped distortion even when the event itself is short.
    # Ramp this dimensionless ratio from half an event width to one full width.
    parallax_event_scale_ratio_soft: float = 0.5
    parallax_event_scale_ratio: float = 1.0


@dataclass(frozen=True)
class EffectMorphologyScores:
    """Cheap morphology scores computed directly from a PSPL fit.

    ``fspl_score`` is the maximum of a compactness score and the signed
    ``- + - + -`` residual-shape score.  ``parallax_score`` requires residual
    support spread over time, then boosts that score when the PSPL brightening
    is long. A significant residual on the scale of an observed main-event
    FWHM can also score highly, including for short, high-magnification events.
    In particular, a large residual amplitude is not penalized: a very long
    event with a strong but broad residual is intentionally kept.

    All score fields are in ``[0, 1]``.  They are ranking features only; the
    physical detector's ``EffectCandidate.score`` remains a Delta-chi-square
    quantity.
    """

    model_width: float
    model_width_cadences: float
    model_center: float
    residual_width: float
    residual_width_cadences: float
    residual_center: float
    residual_model_width_ratio: float
    residual_peak_z: float
    residual_evidence: float
    residual_support_points: int
    residual_profile_support_fraction: float
    residual_profile_effective_bins: float
    model_censored: bool
    residual_censored: bool
    event_width: float
    event_width_source: str
    fspl_short_score: float
    fspl_shape_score: float
    fspl_residual_score: float
    fspl_score: float
    parallax_long_score: float
    parallax_broad_score: float
    parallax_weak_broad_score: float
    parallax_strong_broad_score: float
    parallax_residual_score: float
    intermediate_duration_score: float
    parallax_score: float
    residual_block_width: float = 0.0
    residual_block_width_ratio: float = 0.0
    residual_block_support_fraction: float = 0.0
    residual_block_effective_bins: float = 0.0
    residual_block_evidence: float = 0.0
    parallax_block_score: float = 0.0
    residual_event_width_ratio: float = 0.0
    parallax_event_scale_score: float = 0.0

    def summary_dict(self) -> dict[str, object]:
        """Return JSON-friendly diagnostics for logs and candidate output."""
        return {
            "model_width": float(self.model_width),
            "model_width_cadences": float(self.model_width_cadences),
            "model_center": float(self.model_center),
            "residual_width": float(self.residual_width),
            "residual_width_cadences": float(self.residual_width_cadences),
            "residual_center": float(self.residual_center),
            "residual_model_width_ratio": float(self.residual_model_width_ratio),
            "residual_event_width_ratio": float(self.residual_event_width_ratio),
            "residual_peak_z": float(self.residual_peak_z),
            "residual_evidence": float(self.residual_evidence),
            "residual_support_points": int(self.residual_support_points),
            "residual_profile_support_fraction": float(
                self.residual_profile_support_fraction
            ),
            "residual_profile_effective_bins": float(
                self.residual_profile_effective_bins
            ),
            "residual_block_width": float(self.residual_block_width),
            "residual_block_width_ratio": float(self.residual_block_width_ratio),
            "residual_block_support_fraction": float(
                self.residual_block_support_fraction
            ),
            "residual_block_effective_bins": float(
                self.residual_block_effective_bins
            ),
            "residual_block_evidence": float(self.residual_block_evidence),
            "model_censored": bool(self.model_censored),
            "residual_censored": bool(self.residual_censored),
            "event_width_days": float(self.event_width),
            "event_width_source": str(self.event_width_source),
            "fspl_short_score": float(self.fspl_short_score),
            "fspl_shape_score": float(self.fspl_shape_score),
            "fspl_residual_score": float(self.fspl_residual_score),
            "fspl_score": float(self.fspl_score),
            "parallax_long_score": float(self.parallax_long_score),
            "parallax_broad_score": float(self.parallax_broad_score),
            "parallax_weak_broad_score": float(self.parallax_weak_broad_score),
            "parallax_strong_broad_score": float(self.parallax_strong_broad_score),
            "parallax_residual_score": float(self.parallax_residual_score),
            "intermediate_duration_score": float(
                self.intermediate_duration_score
            ),
            "parallax_block_score": float(self.parallax_block_score),
            "parallax_event_scale_score": float(self.parallax_event_scale_score),
            "parallax_score": float(self.parallax_score),
        }


@dataclass(frozen=True)
class ParallaxSupport:
    """Data-supported temporal extent of a broad parallax residual.

    This is intentionally *not* an event FWHM.  It measures the central
    80-percent span of the positive block-level residual evidence after a
    PSPL fit.  A gap around the fitted ``t0`` and support touching an edge of
    the observing window are both recorded as diagnostics, not eligibility
    vetoes: annual or space parallax is constrained mainly by temporally
    separated wings.
    """

    t_center: float
    t_left: float
    t_right: float
    span: float
    cadence: float
    n_points: int
    n_occupied_blocks: int
    n_active_blocks: int
    effective_blocks: float
    support_fraction: float
    evidence: float
    excess: float
    center_gap: bool = False
    center_gap_days: float = 0.0
    valid: bool = True
    censored: bool = False
    source: str = "projected_pspl_residual"
    reason: str = "ok"

    @classmethod
    def invalid(
        cls,
        *,
        source: str = "projected_pspl_residual",
        reason: str = "unresolved",
        center_gap: bool = False,
        center_gap_days: float = 0.0,
    ) -> "ParallaxSupport":
        nan = float("nan")
        return cls(
            t_center=nan,
            t_left=nan,
            t_right=nan,
            span=nan,
            cadence=nan,
            n_points=0,
            n_occupied_blocks=0,
            n_active_blocks=0,
            effective_blocks=0.0,
            support_fraction=0.0,
            evidence=0.0,
            excess=0.0,
            center_gap=bool(center_gap),
            center_gap_days=float(center_gap_days),
            valid=False,
            censored=False,
            source=str(source),
            reason=str(reason),
        )

    def summary_dict(self) -> dict[str, object]:
        return {
            "t_center": float(self.t_center),
            "t_left": float(self.t_left),
            "t_right": float(self.t_right),
            "support_span_days": float(self.span),
            "cadence_days": float(self.cadence),
            "n_points": int(self.n_points),
            "n_occupied_blocks": int(self.n_occupied_blocks),
            "n_active_blocks": int(self.n_active_blocks),
            "effective_blocks": float(self.effective_blocks),
            "support_fraction": float(self.support_fraction),
            "evidence": float(self.evidence),
            "excess": float(self.excess),
            "center_gap": bool(self.center_gap),
            "center_gap_days": float(self.center_gap_days),
            "valid": bool(self.valid),
            "censored": bool(self.censored),
            "source": str(self.source),
            "reason": str(self.reason),
        }


@dataclass(frozen=True)
class EffectCandidate:
    """Physical detector output used by the routing policy.

    ``decision`` is intentionally left as ``"unrouted"`` by detector
    functions.  :func:`jacscanomaly.effect_routing.route_candidate` applies a
    configurable policy without changing the measured diagnostics.
    """

    effect: str
    score: float
    score_without_compact_blocks: float
    effective_rank: int
    condition_number: float
    coverage: float
    max_point_influence: float
    max_block_influence: float
    subset_stability: float
    best_template_or_direction: Optional[np.ndarray] = None
    seed_parameters: Optional[np.ndarray] = None
    decision: str = "unrouted"
    reason_codes: tuple[str, ...] = ()
    subset_scores: tuple[float, ...] = ()
    subset_diagnostics: tuple[dict[str, object], ...] = ()
    compact_block_mask: Optional[np.ndarray] = None
    score_without_planet: float = float("nan")
    planet_overlap: float = 0.0
    morphology: str = "unclassified"
    observed_signal_scale: Optional[ObservedSignalScale] = None
    parallax_support: Optional[ParallaxSupport] = None
    morphology_score: float = float("nan")
    morphology_diagnostics: Optional[dict[str, object]] = None

    def with_decision(self, decision: str, reason_codes: Iterable[str]) -> "EffectCandidate":
        """Return a copy with the routing decision attached."""
        return EffectCandidate(
            effect=self.effect,
            score=float(self.score),
            score_without_compact_blocks=float(self.score_without_compact_blocks),
            effective_rank=int(self.effective_rank),
            condition_number=float(self.condition_number),
            coverage=float(self.coverage),
            max_point_influence=float(self.max_point_influence),
            max_block_influence=float(self.max_block_influence),
            subset_stability=float(self.subset_stability),
            best_template_or_direction=None
            if self.best_template_or_direction is None
            else np.asarray(self.best_template_or_direction, dtype=float).copy(),
            seed_parameters=None
            if self.seed_parameters is None
            else np.asarray(self.seed_parameters, dtype=float).copy(),
            decision=str(decision),
            reason_codes=tuple(dict.fromkeys(str(code) for code in reason_codes)),
            subset_scores=tuple(float(x) for x in self.subset_scores),
            subset_diagnostics=tuple(dict(row) for row in self.subset_diagnostics),
            compact_block_mask=None
            if self.compact_block_mask is None
            else np.asarray(self.compact_block_mask, dtype=bool).copy(),
            score_without_planet=float(self.score_without_planet),
            planet_overlap=float(self.planet_overlap),
            morphology=str(self.morphology),
            observed_signal_scale=self.observed_signal_scale,
            parallax_support=self.parallax_support,
            morphology_score=float(self.morphology_score),
            morphology_diagnostics=None
            if self.morphology_diagnostics is None
            else dict(self.morphology_diagnostics),
        )

    def with_probe(
        self,
        *,
        score: float,
        seed_parameters: Optional[np.ndarray] = None,
        decision: str = "unrouted",
        reason_codes: Iterable[str] = (),
    ) -> "EffectCandidate":
        """Return a candidate updated with an exact-probe improvement."""
        return EffectCandidate(
            effect=self.effect,
            score=float(score),
            score_without_compact_blocks=float(self.score_without_compact_blocks),
            effective_rank=self.effective_rank,
            condition_number=self.condition_number,
            coverage=self.coverage,
            max_point_influence=self.max_point_influence,
            max_block_influence=self.max_block_influence,
            subset_stability=self.subset_stability,
            best_template_or_direction=self.best_template_or_direction,
            seed_parameters=self.seed_parameters if seed_parameters is None else seed_parameters,
            decision=decision,
            reason_codes=tuple(dict.fromkeys((*self.reason_codes, *tuple(reason_codes)))),
            subset_scores=self.subset_scores,
            subset_diagnostics=self.subset_diagnostics,
            compact_block_mask=self.compact_block_mask,
            score_without_planet=self.score_without_planet,
            planet_overlap=self.planet_overlap,
            morphology=self.morphology,
            observed_signal_scale=self.observed_signal_scale,
            parallax_support=self.parallax_support,
            morphology_score=float(self.morphology_score),
            morphology_diagnostics=None
            if self.morphology_diagnostics is None
            else dict(self.morphology_diagnostics),
        )

    def with_morphology(
        self,
        *,
        score: float,
        diagnostics: Optional[dict[str, object]] = None,
    ) -> "EffectCandidate":
        """Attach the cheap morphology score without changing physical scores."""
        return replace(
            self,
            morphology_score=float(score),
            morphology_diagnostics=(
                None if diagnostics is None else _json_safe(dict(diagnostics))
            ),
        )

    def summary_dict(self) -> dict[str, object]:
        """Return JSON-friendly scalar diagnostics."""
        row: dict[str, object] = {
            "effect": self.effect,
            "score": float(self.score),
            "score_without_compact_blocks": float(self.score_without_compact_blocks),
            "effective_rank": int(self.effective_rank),
            "condition_number": float(self.condition_number),
            "coverage": float(self.coverage),
            "max_point_influence": float(self.max_point_influence),
            "max_block_influence": float(self.max_block_influence),
            "subset_stability": float(self.subset_stability),
            "score_without_planet": float(self.score_without_planet),
            "planet_overlap": float(self.planet_overlap),
            "morphology": self.morphology,
            "morphology_score": float(self.morphology_score),
            "morphology_diagnostics": _json_safe(self.morphology_diagnostics),
            "observed_signal_scale": (
                None
                if self.observed_signal_scale is None
                else self.observed_signal_scale.summary_dict()
            ),
            "parallax_support": (
                None
                if self.parallax_support is None
                else self.parallax_support.summary_dict()
            ),
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "subset_diagnostics": _json_safe(self.subset_diagnostics),
        }
        if self.best_template_or_direction is not None:
            row["best_template_or_direction"] = np.asarray(
                self.best_template_or_direction, dtype=float
            ).tolist()
        if self.seed_parameters is not None:
            row["seed_parameters"] = np.asarray(self.seed_parameters, dtype=float).tolist()
        return row


@dataclass(frozen=True)
class _ProjectedScore:
    score: float
    rank: int
    condition_number: float
    fitted: np.ndarray
    support: np.ndarray
    point_influence: float
    coefficient: float = 0.0
    information: float = 0.0
    unmatched_energy: float = 0.0


def _as_2d(matrix: Optional[np.ndarray], n: int) -> np.ndarray:
    if matrix is None:
        return np.empty((n, 0), dtype=float)
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError("Jacobian/template arrays must have shape (n_points, n_columns).")
    return arr


def _orthonormal_basis(matrix: np.ndarray, rtol: float) -> tuple[np.ndarray, ProjectionDiagnostics]:
    """Build a rank-aware orthonormal basis without materializing ``P_perp``."""
    n, p = matrix.shape
    if p == 0:
        return np.empty((n, 0), dtype=float), ProjectionDiagnostics(
            n_points=n,
            n_parameters=0,
            effective_rank=0,
            condition_number=1.0,
            singular_values=(),
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Nuisance Jacobian contains non-finite values.")

    # SVD gives stable rank and condition diagnostics even when the PSPL
    # tangent directions are nearly collinear with flux parameters.
    u, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    if singular.size == 0:
        rank = 0
    else:
        cutoff = float(rtol) * max(float(singular[0]), 1.0)
        rank = int(np.count_nonzero(singular > cutoff))
    q = u[:, :rank]
    nonzero = singular[singular > (float(rtol) * max(float(singular[0]), 1.0))] if singular.size else singular
    condition = float(nonzero[0] / nonzero[-1]) if nonzero.size else float("inf")
    return q, ProjectionDiagnostics(
        n_points=n,
        n_parameters=p,
        effective_rank=rank,
        condition_number=condition,
        singular_values=tuple(float(x) for x in singular),
    )


def project_out_nuisance(
    vector: np.ndarray,
    nuisance_jacobian: Optional[np.ndarray],
    *,
    rtol: float = 1.0e-10,
) -> tuple[np.ndarray, ProjectionDiagnostics]:
    """Project a vector orthogonally away from a nuisance Jacobian.

    The calculation is ``v - Q(Q.T @ v)``.  No dense ``n x n`` projection
    matrix is constructed.
    """
    v = np.asarray(vector, dtype=float).reshape(-1)
    J = _as_2d(nuisance_jacobian, v.size)
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains non-finite values.")
    q, diagnostics = _orthonormal_basis(J, rtol)
    return v - q @ (q.T @ v), diagnostics


def _projected_score(
    z: np.ndarray,
    template: np.ndarray,
    nuisance_jacobian: Optional[np.ndarray],
    mask: np.ndarray,
    *,
    rtol: float,
) -> _ProjectedScore:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return _ProjectedScore(
            0.0,
            0,
            float("inf"),
            np.zeros_like(z),
            np.zeros_like(z, dtype=bool),
            0.0,
        )

    zs = np.asarray(z[indices], dtype=float)
    hs = np.asarray(template[indices], dtype=float)
    Js = _as_2d(nuisance_jacobian, z.size)[indices]
    q, diagnostics = _orthonormal_basis(Js, rtol)
    zp = zs - q @ (q.T @ zs)
    hp = hs - q @ (q.T @ hs)
    gram = float(hp @ hp)
    if not np.isfinite(gram) or gram <= 0.0:
        return _ProjectedScore(
            0.0,
            diagnostics.effective_rank,
            diagnostics.condition_number,
            np.zeros_like(z),
            np.zeros_like(z, dtype=bool),
            0.0,
            0.0,
            gram,
            float(np.sum(zp * zp)),
        )

    b = float(hp @ zp)
    coefficient = b / gram
    fitted = np.zeros_like(z)
    fitted[indices] = coefficient * hp
    point_energy = fitted * fitted
    total_energy = float(np.sum(point_energy))
    max_point = float(np.max(point_energy) / total_energy) if total_energy > 0.0 else 0.0
    support = np.zeros_like(z, dtype=bool)
    threshold = max(float(np.max(np.abs(hp))) * 1.0e-3, 1.0e-12)
    support[indices] = np.abs(hp) >= threshold
    return _ProjectedScore(
        score=float(b * coefficient),
        rank=diagnostics.effective_rank,
        condition_number=diagnostics.condition_number,
        fitted=fitted,
        support=support,
        point_influence=max_point,
        coefficient=float(coefficient),
        information=gram,
        unmatched_energy=float(max(np.sum(zp * zp) - b * coefficient, 0.0)),
    )


def _projected_template_scores(
    z: np.ndarray,
    templates: np.ndarray,
    nuisance_jacobian: Optional[np.ndarray],
    mask: np.ndarray,
    *,
    rtol: float,
) -> np.ndarray:
    """Score a template bank with one nuisance decomposition.

    The nuisance Jacobian and the valid-data mask are shared by all FSPL
    templates.  Projecting the whole bank at once avoids one SVD per template
    while remaining algebraically equivalent to :func:`_projected_score`.
    """
    residual = np.asarray(z, dtype=float).reshape(-1)
    bank = np.asarray(templates, dtype=float)
    if bank.ndim == 1:
        bank = bank[None, :]
    if bank.ndim != 2 or bank.shape[1] != residual.size:
        raise ValueError("templates must have shape (n_templates, n_points).")
    use = np.asarray(mask, dtype=bool).reshape(-1)
    if use.size != residual.size:
        raise ValueError("mask must have the same length as z.")
    indices = np.flatnonzero(use)
    if indices.size == 0:
        return np.zeros(bank.shape[0], dtype=float)

    zs = residual[indices]
    hs = bank[:, indices]
    Js = _as_2d(nuisance_jacobian, residual.size)[indices]
    q, _ = _orthonormal_basis(Js, rtol)
    zp = zs - q @ (q.T @ zs)
    # Templates are rows, so their nuisance coefficients are ``hs @ q``.
    hp = hs - (hs @ q) @ q.T
    gram = np.einsum("ij,ij->i", hp, hp)
    matched = hp @ zp
    scores = np.zeros(bank.shape[0], dtype=float)
    valid = np.isfinite(gram) & np.isfinite(matched) & (gram > 0.0)
    scores[valid] = matched[valid] * matched[valid] / gram[valid]
    return scores


def _subset_stability(scores: Sequence[float]) -> float:
    finite = np.asarray([x for x in scores if np.isfinite(x)], dtype=float)
    if finite.size < 2:
        return 1.0 if finite.size else 0.0
    mean = float(np.mean(finite))
    if mean <= 0.0:
        return 0.0
    return float(np.clip(1.0 - np.std(finite) / (mean + 1.0e-12), 0.0, 1.0))


def _direction_stability(rows: Sequence[dict[str, object]], full_direction: np.ndarray) -> float:
    """Compare physical directions and normalized amplitudes, not raw scores."""
    valid = [row for row in rows if bool(row.get("valid", False))]
    if not valid:
        return 0.0
    direction = np.asarray(full_direction, dtype=float).reshape(-1)
    norm = max(float(np.linalg.norm(direction)), 1.0e-30)
    direction = direction / norm
    cosines = []
    amplitudes = []
    for row in valid:
        row_direction = np.asarray(row.get("direction", ()), dtype=float).reshape(-1)
        if row_direction.size != direction.size:
            continue
        row_norm = float(np.linalg.norm(row_direction))
        if row_norm <= 0.0:
            continue
        cosines.append(float(np.clip(np.dot(direction, row_direction / row_norm), -1.0, 1.0)))
        amplitudes.append(float(row.get("normalized_amplitude", 0.0)))
    if not cosines:
        return 0.0
    # A single subset with a reversed physical direction is not a stable
    # detection even when the mean cosine looks acceptable.  Use the worst
    # valid subset so sign-flip injections fail open to fallback/probe.
    direction_score = float(np.min([(cosine + 1.0) * 0.5 for cosine in cosines]))
    amplitude_score = 1.0
    finite_amp = np.asarray([x for x in amplitudes if np.isfinite(x) and x > 0.0], dtype=float)
    if finite_amp.size >= 2:
        amplitude_score = float(np.clip(np.min(finite_amp) / np.max(finite_amp), 0.0, 1.0))
    return float(np.clip(direction_score * amplitude_score, 0.0, 1.0))


def find_compact_blocks(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    *,
    sigma: float = 5.0,
    max_blocks: int = 1,
    max_span: float = 2.0,
    max_gap: Optional[float] = None,
) -> np.ndarray:
    """Find at most a few compact high-residual blocks.

    This helper is intentionally conservative: a block wider than
    ``max_span`` or separated by a season-sized gap is never removed.  That
    prevents a broad parallax wing from being silently treated as a planet
    mask.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    z = np.asarray(standardized_residual, dtype=float).reshape(-1)
    if t.size != z.size:
        raise ValueError("time and standardized_residual must have the same length.")
    if t.size == 0:
        return np.zeros(0, dtype=bool)
    active = np.isfinite(t) & np.isfinite(z) & (np.abs(z) >= float(sigma))
    blocks: list[tuple[float, int, int]] = []
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    for start in starts:
        end = int(start)
        while end + 1 < t.size and active[end + 1]:
            if max_gap is not None and (t[end + 1] - t[end]) > float(max_gap):
                break
            end += 1
        span = float(t[end] - t[start])
        if span <= float(max_span):
            strength = float(np.sum(np.abs(z[start : end + 1])))
            blocks.append((strength, int(start), end))
    blocks.sort(reverse=True)
    selected = blocks[: max(0, int(max_blocks))]
    mask = np.zeros(t.size, dtype=bool)
    for _, start, end in selected:
        mask[start : end + 1] = True
    return mask


def _block_influence(time: np.ndarray, z: np.ndarray, fitted: np.ndarray, *, max_span: float) -> float:
    mask = find_compact_blocks(time, z, sigma=5.0, max_blocks=1, max_span=max_span)
    energy = fitted * fitted
    total = float(np.sum(energy))
    return float(np.sum(energy[mask]) / total) if total > 0.0 else 0.0


def _validated_mask(mask: Optional[np.ndarray], size: int, name: str) -> np.ndarray:
    if mask is None:
        return np.zeros(size, dtype=bool)
    value = np.asarray(mask, dtype=bool).reshape(-1)
    if value.size != size:
        raise ValueError(f"{name} must have the same length as time.")
    return value


def _energy_overlap(values: np.ndarray, mask: np.ndarray) -> float:
    energy = np.square(np.asarray(values, dtype=float))
    total = float(np.sum(energy))
    return float(np.sum(energy[mask]) / total) if total > 0.0 else 0.0


def _weighted_span(time: np.ndarray, weights: np.ndarray) -> float:
    t = np.asarray(time, dtype=float)
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    valid = np.isfinite(t) & np.isfinite(w) & (w > 0.0)
    if np.count_nonzero(valid) < 2:
        return 0.0
    order = np.argsort(t[valid])
    ts = t[valid][order]
    ws = w[valid][order]
    cumulative = np.cumsum(ws)
    cumulative /= cumulative[-1]
    lo = float(np.interp(0.05, cumulative, ts))
    hi = float(np.interp(0.95, cumulative, ts))
    return max(hi - lo, 0.0)


def _weighted_interval(
    time: np.ndarray,
    weights: np.ndarray,
    *,
    low: float,
    high: float,
) -> tuple[float, float, float]:
    """Return weighted low/high endpoints and total weight."""
    t = np.asarray(time, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(w) & (w > 0.0)
    if np.count_nonzero(valid) < 2:
        return float("nan"), float("nan"), 0.0
    order = np.argsort(t[valid])
    ts = t[valid][order]
    ws = w[valid][order]
    cumulative = np.cumsum(ws)
    total = float(cumulative[-1])
    if not np.isfinite(total) or total <= 0.0:
        return float("nan"), float("nan"), 0.0
    # The cumulative coordinate is monotone and can contain repeated values
    # only for zero weights, which were removed above.
    quantiles = np.interp(
        [float(low), 0.50, float(high)],
        cumulative / total,
        ts,
    )
    return float(quantiles[0]), float(quantiles[2]), total


def _ramp(value: float, soft: float, hard: float) -> float:
    """Continuous increasing ramp with stable behavior for bad inputs."""
    value = float(value)
    soft = float(soft)
    hard = float(hard)
    if not np.isfinite(value):
        return 0.0
    if hard <= soft:
        return float(value >= hard)
    return float(np.clip((value - soft) / (hard - soft), 0.0, 1.0))


def _decreasing_ramp(value: float, hard: float, soft: float) -> float:
    """Continuous decreasing ramp, one for ``value <= hard``."""
    value = float(value)
    hard = float(hard)
    soft = float(soft)
    if not np.isfinite(value):
        return 0.0
    if soft <= hard:
        return float(value <= hard)
    return float(np.clip((soft - value) / (soft - hard), 0.0, 1.0))


def _median_for_mask(values: np.ndarray, mask: np.ndarray) -> float:
    selected = np.asarray(values, dtype=float)[np.asarray(mask, dtype=bool)]
    return float(np.nanmedian(selected)) if selected.size else float("nan")


def _profile_residual_morphology(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    *,
    floor: float,
    n_bins: int,
) -> tuple[float, float, float, int, float]:
    """Summarize broad residual support with a small equal-time profile.

    The median in each bin deliberately makes a one-point spike disappear
    when it is surrounded by normal points, while a weak residual repeated
    over a long interval remains visible.  Point-level widths are still used
    separately for the sparse FSPL branch.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    z = np.asarray(standardized_residual, dtype=float).reshape(-1)
    valid = np.isfinite(t) & np.isfinite(z)
    if np.count_nonzero(valid) < 4:
        return 0.0, 0.0, 0.0, 0, 0.0
    tv = t[valid]
    zv = z[valid]
    order = np.argsort(tv)
    tv = tv[order]
    zv = zv[order]
    left, right = float(tv[0]), float(tv[-1])
    if not np.isfinite(left) or not np.isfinite(right) or right <= left:
        return 0.0, 0.0, 0.0, 0, 0.0
    bins = max(8, min(int(n_bins), int(max(8, 2 * np.sqrt(tv.size)))))
    edges = np.linspace(left, right, bins + 1)
    index = np.searchsorted(edges, tv, side="right") - 1
    index = np.clip(index, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profile = np.full(bins, np.nan, dtype=float)
    occupied = np.zeros(bins, dtype=bool)
    for bin_index in range(bins):
        selected = index == bin_index
        if np.any(selected):
            occupied[bin_index] = True
            profile[bin_index] = float(np.nanmedian(np.abs(zv[selected])))
    profile_weights = np.square(np.maximum(profile - max(float(floor), 0.0), 0.0))
    profile_weights[~occupied] = 0.0
    active = profile_weights > 0.0
    n_occupied = int(np.count_nonzero(occupied))
    n_active = int(np.count_nonzero(active))
    support_fraction = float(n_active / max(n_occupied, 1))
    total = float(np.sum(profile_weights))
    effective_bins = (
        float(total * total / np.sum(profile_weights * profile_weights))
        if total > 0.0 and np.sum(profile_weights * profile_weights) > 0.0
        else 0.0
    )
    profile_evidence = (
        float(1.0 - np.exp(-np.sqrt(total) / 3.0))
        if total > 0.0
        else 0.0
    )
    if total <= 0.0:
        return 0.0, support_fraction, effective_bins, n_active, profile_evidence
    valid_profile = profile_weights > 0.0
    profile_left, profile_right, _ = _weighted_interval(
        centers[valid_profile],
        profile_weights[valid_profile],
        low=0.10,
        high=0.90,
    )
    width = (
        max(float(profile_right - profile_left), 0.0)
        if np.isfinite(profile_left) and np.isfinite(profile_right)
        else 0.0
    )
    return width, support_fraction, effective_bins, n_active, profile_evidence


def measure_parallax_support(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    *,
    center: Optional[float] = None,
    valid_mask: Optional[np.ndarray] = None,
    n_bins: int,
    clip_sigma: float,
) -> ParallaxSupport:
    """Measure broad, data-supported residual extent for parallax routing.

    A parallax residual can be much smaller than one per-point sigma while
    remaining coherent over thousands of observations.  For each equal-time
    block, estimate its signed mean and compare it with the standard error of
    that mean.  The total block statistic is compared with its null
    expectation rather than thresholding individual points.  The returned
    support span is a weighted time interval of *observed residual evidence*;
    no value is interpolated through a cadence or seasonal gap.

    ``center`` is optional and only records whether a fitted ``t0`` falls in
    an observational gap.  It is not an eligibility requirement.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    z = np.asarray(standardized_residual, dtype=float).reshape(-1)
    if t.size != z.size:
        raise ValueError("time and standardized_residual must have the same length.")
    if valid_mask is None:
        valid = np.ones(t.size, dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if valid.size != t.size:
            raise ValueError("valid_mask must have the same length as time.")
    valid &= np.isfinite(t) & np.isfinite(z)
    if np.count_nonzero(valid) < 8:
        return ParallaxSupport.invalid(reason="too_few_finite_points")
    tv = t[valid]
    zv = z[valid]
    order = np.argsort(tv)
    tv = tv[order]
    zv = zv[order]
    left, right = float(tv[0]), float(tv[-1])
    if not np.isfinite(left) or not np.isfinite(right) or right <= left:
        return ParallaxSupport.invalid(reason="nonpositive_time_span")

    positive_steps = np.diff(tv)
    positive_steps = positive_steps[
        np.isfinite(positive_steps) & (positive_steps > 0.0)
    ]
    cadence = (
        float(np.median(positive_steps))
        if positive_steps.size
        else float("nan")
    )
    center_gap = False
    center_gap_days = 0.0
    if center is not None and np.isfinite(center):
        nearest = float(np.min(np.abs(tv - float(center))))
        center_tolerance = max(
            0.5 * cadence if np.isfinite(cadence) and cadence > 0.0 else 0.0,
            np.finfo(float).eps,
        )
        if nearest > center_tolerance:
            insertion = int(np.searchsorted(tv, float(center), side="left"))
            if 0 < insertion < tv.size:
                center_gap_days = float(tv[insertion] - tv[insertion - 1])
                center_gap = bool(
                    center_gap_days
                    > max(3.0 * cadence, np.finfo(float).eps)
                    if np.isfinite(cadence) and cadence > 0.0
                    else center_gap_days > 0.0
                )

    bins = max(8, min(int(n_bins), int(max(8, 2 * np.sqrt(tv.size)))))
    edges = np.linspace(left, right, bins + 1)
    index = np.searchsorted(edges, tv, side="right") - 1
    index = np.clip(index, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    global_center = float(np.nanmedian(zv))
    global_mad = float(np.nanmedian(np.abs(zv - global_center)))
    noise_scale = max(1.0, 1.4826 * global_mad)
    clip = max(float(clip_sigma), 1.0) * noise_scale
    block_q2 = np.zeros(bins, dtype=float)
    occupied = np.zeros(bins, dtype=bool)
    for bin_index in range(bins):
        selected = index == bin_index
        if not np.any(selected):
            continue
        occupied[bin_index] = True
        values = zv[selected]
        block_center = float(np.nanmedian(values))
        clipped = np.clip(values, block_center - clip, block_center + clip)
        block_mean = float(np.nanmean(clipped))
        count = float(values.size)
        block_q2[bin_index] = count * (block_mean / noise_scale) ** 2

    occupied_count = int(np.count_nonzero(occupied))
    if occupied_count < 2:
        return ParallaxSupport.invalid(
            reason="too_few_occupied_blocks",
            center_gap=center_gap,
            center_gap_days=center_gap_days,
        )
    q2 = block_q2[occupied]
    expected = float(occupied_count)
    total = float(np.sum(q2))
    excess = total - expected
    evidence = max(0.0, excess / np.sqrt(max(2.0 * expected, 1.0)))

    weights = np.maximum(block_q2 - 1.0, 0.0)
    weights[~occupied] = 0.0
    active = weights > 0.0
    active_count = int(np.count_nonzero(active))
    support_fraction = float(active_count / max(occupied_count, 1))
    weight_total = float(np.sum(weights))
    effective_bins = (
        float(weight_total * weight_total / np.sum(weights * weights))
        if weight_total > 0.0 and np.sum(weights * weights) > 0.0
        else 0.0
    )
    if weight_total <= 0.0 or active_count < 2:
        return ParallaxSupport(
            t_center=float("nan"),
            t_left=float("nan"),
            t_right=float("nan"),
            span=float("nan"),
            cadence=cadence,
            n_points=int(tv.size),
            n_occupied_blocks=occupied_count,
            n_active_blocks=active_count,
            effective_blocks=effective_bins,
            support_fraction=support_fraction,
            evidence=evidence,
            excess=excess,
            center_gap=center_gap,
            center_gap_days=center_gap_days,
            valid=False,
            censored=False,
            reason=(
                "no_broad_block_excess"
                if weight_total <= 0.0
                else "too_few_active_blocks"
            ),
        )
    block_left, block_right, _ = _weighted_interval(
        centers[active],
        weights[active],
        low=0.10,
        high=0.90,
    )
    span = (
        max(float(block_right - block_left), 0.0)
        if np.isfinite(block_left) and np.isfinite(block_right)
        else float("nan")
    )
    if not np.isfinite(span) or span <= 0.0:
        return ParallaxSupport(
            t_center=float("nan"),
            t_left=float(block_left),
            t_right=float(block_right),
            span=float("nan"),
            cadence=cadence,
            n_points=int(tv.size),
            n_occupied_blocks=occupied_count,
            n_active_blocks=active_count,
            effective_blocks=effective_bins,
            support_fraction=support_fraction,
            evidence=evidence,
            excess=excess,
            center_gap=center_gap,
            center_gap_days=center_gap_days,
            valid=False,
            censored=False,
            reason="nonpositive_support_span",
        )
    support_center, _, _ = _weighted_interval(
        centers[active],
        weights[active],
        low=0.50,
        high=0.50,
    )
    active_indices = np.flatnonzero(active)
    occupied_indices = np.flatnonzero(occupied)
    return ParallaxSupport(
        t_center=float(support_center),
        t_left=float(block_left),
        t_right=float(block_right),
        span=float(span),
        cadence=cadence,
        n_points=int(tv.size),
        n_occupied_blocks=occupied_count,
        n_active_blocks=active_count,
        effective_blocks=effective_bins,
        support_fraction=support_fraction,
        evidence=evidence,
        excess=excess,
        center_gap=center_gap,
        center_gap_days=center_gap_days,
        valid=True,
        censored=bool(
            active_indices[0] == occupied_indices[0]
            or active_indices[-1] == occupied_indices[-1]
        ),
    )


def _signed_block_residual_morphology(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    *,
    n_bins: int,
    clip_sigma: float,
) -> tuple[float, float, float, float, float]:
    """Compatibility adapter for morphology-score block diagnostics."""
    support = measure_parallax_support(
        time,
        standardized_residual,
        n_bins=n_bins,
        clip_sigma=clip_sigma,
    )
    return (
        float(support.span) if support.valid else 0.0,
        float(support.support_fraction),
        float(support.effective_blocks),
        float(support.evidence),
        float(support.excess),
    )


def _coherent_support_mask(
    time: np.ndarray,
    support: np.ndarray,
    *,
    cadence: float,
    min_run: int = 2,
) -> np.ndarray:
    """Keep short time-contiguous residual runs and remove isolated noise."""
    t = np.asarray(time, dtype=float).reshape(-1)
    mask = np.asarray(support, dtype=bool).reshape(-1)
    if t.size != mask.size or not np.any(mask):
        return np.zeros(mask.size, dtype=bool)
    indices = np.flatnonzero(mask)
    if indices.size < int(min_run):
        return np.zeros(mask.size, dtype=bool)
    gap_limit = max(3.0 * float(cadence), 1.0e-6) if np.isfinite(cadence) else np.inf
    breaks = np.flatnonzero(
        (np.diff(indices) > 1)
        | (np.diff(t[indices]) > gap_limit)
    )
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, indices.size]
    lengths = ends - starts
    coherent = np.zeros(mask.size, dtype=bool)
    # A physical compact residual normally supplies several consecutive
    # cadences.  Keep every sufficiently long run; if the data contain only
    # two-point runs, retain only the longest one so two unrelated noise
    # excursions cannot manufacture a huge weighted span.
    long_runs = [(start, end) for start, end in zip(starts, ends) if end - start >= 3]
    if long_runs:
        selected_runs = long_runs
    elif np.any(lengths >= int(min_run)):
        selected_index = int(np.argmax(lengths))
        selected_runs = [(starts[selected_index], ends[selected_index])]
    else:
        selected_runs = []
    for start, end in selected_runs:
        coherent[indices[start:end]] = True
    return coherent


def _fspl_signed_support_topology(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    support: np.ndarray,
    *,
    t0: float,
    residual_center: float,
    residual_width: float,
    cadence: float,
    shape_sigma: float,
) -> float:
    """Score ordered signed support with the FSPL ``- + - + -`` topology."""
    t = np.asarray(time, dtype=float).reshape(-1)
    z = np.asarray(standardized_residual, dtype=float).reshape(-1)
    support_mask = np.asarray(support, dtype=bool).reshape(-1)
    if t.size != z.size or t.size != support_mask.size:
        raise ValueError("time, residual, and support must have equal lengths.")
    use = support_mask & np.isfinite(t) & np.isfinite(z)
    indices = np.flatnonzero(use)
    if indices.size < 6:
        return 0.0

    cadence_value = float(cadence)
    cadence_scale = (
        max(cadence_value, 1.0e-12)
        if np.isfinite(cadence_value) and cadence_value > 0.0
        else 1.0e-12
    )
    gap_limit = (
        max(3.0 * cadence_value, 1.0e-6)
        if np.isfinite(cadence_value) and cadence_value > 0.0
        else np.inf
    )
    support_times = t[indices]
    support_signs = np.sign(z[indices])
    breaks = np.flatnonzero(
        (np.diff(support_times) > gap_limit)
        | (support_signs[1:] != support_signs[:-1])
    )
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, indices.size]
    runs: list[dict[str, float | int]] = []
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        run_indices = indices[start:end]
        run_values = z[run_indices]
        run_median = float(np.median(run_values))
        runs.append(
            {
                "sign": float(np.sign(run_median)),
                "center": float(np.median(t[run_indices])),
                "lo": float(t[run_indices[0]]),
                "hi": float(t[run_indices[-1]]),
                "value": run_median,
                "count": int(run_indices.size),
            }
        )
    if len(runs) < 3:
        return 0.0

    def distance_to_t0(run: dict[str, float | int]) -> float:
        lo = float(run["lo"])
        hi = float(run["hi"])
        if lo <= float(t0) <= hi:
            return 0.0
        return min(abs(float(t0) - lo), abs(float(t0) - hi))

    negative_runs = [run for run in runs if float(run["sign"]) < 0.0]
    if not negative_runs:
        return 0.0
    central = min(negative_runs, key=distance_to_t0)
    central_limit = max(
        float(residual_width) if np.isfinite(residual_width) else 0.0,
        5.0 * cadence_scale,
    )
    if distance_to_t0(central) > central_limit:
        return 0.0

    central_lo = float(central["lo"])
    central_hi = float(central["hi"])
    left_positive_candidates = [
        run
        for run in runs
        if float(run["sign"]) > 0.0 and float(run["hi"]) < central_lo
    ]
    right_positive_candidates = [
        run
        for run in runs
        if float(run["sign"]) > 0.0 and float(run["lo"]) > central_hi
    ]
    left_positive = (
        max(left_positive_candidates, key=lambda run: float(run["center"]))
        if left_positive_candidates
        else None
    )
    right_positive = (
        min(right_positive_candidates, key=lambda run: float(run["center"]))
        if right_positive_candidates
        else None
    )
    if left_positive is None or right_positive is None:
        return 0.0

    left_outer_candidates = [
        run
        for run in negative_runs
        if float(run["hi"]) < float(left_positive["lo"])
    ]
    right_outer_candidates = [
        run
        for run in negative_runs
        if float(run["lo"]) > float(right_positive["hi"])
    ]
    left_outer = (
        max(left_outer_candidates, key=lambda run: float(run["center"]))
        if left_outer_candidates
        else None
    )
    right_outer = (
        min(right_outer_candidates, key=lambda run: float(run["center"]))
        if right_outer_candidates
        else None
    )

    def run_score(run: dict[str, float | int], expected_sign: float) -> float:
        strength = _ramp(
            expected_sign * float(run["value"]),
            1.0,
            float(shape_sigma),
        )
        count_score = min(1.0, float(run["count"]) / 3.0)
        return strength * count_score

    def pair_symmetry(
        left_run: dict[str, float | int],
        right_run: dict[str, float | int],
        *,
        center: float,
        value: bool,
    ) -> float:
        if value:
            left_value = abs(float(left_run["value"]))
            right_value = abs(float(right_run["value"]))
            denominator = max(left_value + right_value, 1.0e-12)
            difference = abs(left_value - right_value)
        else:
            left_distance = center - float(left_run["center"])
            right_distance = float(right_run["center"]) - center
            denominator = max(left_distance + right_distance, 1.0e-12)
            difference = abs(left_distance - right_distance)
        return float(np.clip(1.0 - difference / denominator, 0.0, 1.0))

    inner_scores = np.asarray(
        [
            run_score(left_positive, 1.0),
            run_score(central, -1.0),
            run_score(right_positive, 1.0),
        ],
        dtype=float,
    )
    inner_count_score = min(
        1.0,
        min(
            float(left_positive["count"]),
            float(central["count"]),
            float(right_positive["count"]),
        )
        / 3.0,
    )
    inner_score = float(
        np.prod(inner_scores)
        * pair_symmetry(left_positive, right_positive, center=float(t0), value=True)
        * pair_symmetry(left_positive, right_positive, center=float(t0), value=False)
        * inner_count_score
        * np.exp(
            -0.5
            * (
                abs(float(residual_center) - float(t0))
                / max(central_limit, cadence_scale)
            )
            ** 2
        )
    )

    outer_score = 0.0
    if left_outer is not None and right_outer is not None:
        outer_score = float(
            run_score(left_outer, -1.0)
            * run_score(right_outer, -1.0)
            * pair_symmetry(left_outer, right_outer, center=float(t0), value=True)
            * pair_symmetry(left_outer, right_outer, center=float(t0), value=False)
        )
    # Keep a partial central pattern useful when the observing window cuts off
    # one or both outer wings, but give the complete five-lobe pattern the full
    # weight.
    return float(np.clip(inner_score * (0.5 + 0.5 * outer_score), 0.0, 1.0))


def compute_effect_morphology_scores(
    fit,
    *,
    config: Optional[EffectMorphologyConfig] = None,
) -> EffectMorphologyScores:
    """Compute fast FSPL/parallax morphology scores from a PSPL fit.

    This is an ``O(n log n + B*n/B)`` NumPy pass (one time sort and a small
    profile with ``B`` bins) and does not call VBMicrolensing, JAX, SVD, or an
    optimizer.  It is intended for the first-stage ``detect_effects`` gate:

    * FSPL is an automatic exact-probe candidate for an observed FWHM below
      the short-duration boundary.  In the intermediate range, its signed
      negative/positive/negative/positive/negative residual topology is the
      additional route into the probe.
    * Parallax is an automatic exact-probe candidate for a long brightening.
      In the intermediate range, only temporally broad residual support can
      route it into the probe.

    The returned values are deliberately separate from the physical
    projected-Delta-chi-square scores, so routing calibration remains intact.
    """
    cfg = EffectMorphologyConfig() if config is None else config
    time = np.asarray(fit.time, dtype=float).reshape(-1)
    residual = np.asarray(fit.residual, dtype=float).reshape(-1)
    ferr = np.asarray(fit.ferr, dtype=float).reshape(-1)
    params = np.asarray(fit.params, dtype=float).reshape(-1)
    if not (time.size == residual.size == ferr.size):
        raise ValueError("fit time, residual, and ferr must have equal lengths.")
    if params.size < 3:
        raise ValueError("A PSPL fit must contain at least (t0, tE, u0).")
    if int(cfg.profile_bins) < 8:
        raise ValueError("profile_bins must be at least 8.")
    if float(cfg.residual_sigma) < 0.0:
        raise ValueError("residual_sigma must be non-negative.")

    valid = np.isfinite(time) & np.isfinite(residual) & np.isfinite(ferr) & (ferr > 0.0)
    if np.count_nonzero(valid) < 4:
        nan = float("nan")
        return EffectMorphologyScores(
            model_width=nan,
            model_width_cadences=nan,
            model_center=float(params[0]),
            residual_width=0.0,
            residual_width_cadences=0.0,
            residual_center=nan,
            residual_model_width_ratio=nan,
            residual_peak_z=0.0,
            residual_evidence=0.0,
            residual_support_points=0,
            residual_profile_support_fraction=0.0,
            residual_profile_effective_bins=0.0,
            model_censored=True,
            residual_censored=False,
            event_width=nan,
            event_width_source="unresolved",
            fspl_short_score=0.0,
            fspl_shape_score=0.0,
            fspl_residual_score=0.0,
            fspl_score=0.0,
            parallax_long_score=0.0,
            parallax_broad_score=0.0,
            parallax_weak_broad_score=0.0,
            parallax_strong_broad_score=0.0,
            parallax_residual_score=0.0,
            intermediate_duration_score=0.0,
            parallax_score=0.0,
            residual_event_width_ratio=0.0,
            parallax_event_scale_score=0.0,
        )

    t = time[valid]
    z = residual[valid] / np.maximum(ferr[valid], 1.0e-12)
    order = np.argsort(t)
    t = t[order]
    z = z[order]
    ferr_valid = ferr[valid][order]
    A0, _ = _pspl_magnification_and_jacobian(t, params[:3])
    model_excess = np.maximum(A0 - 1.0, 0.0)
    model_peak = float(np.nanmax(model_excess)) if model_excess.size else 0.0
    # Square-root weights retain the wings of a high-magnification event while
    # still making the central brightening dominate the interval.
    model_weights = np.sqrt(
        np.maximum(model_excess / max(model_peak, 1.0e-30), 0.0)
    )
    model_left, model_right, _ = _weighted_interval(
        t,
        model_weights,
        low=cfg.model_low_quantile,
        high=cfg.model_high_quantile,
    )
    model_width = (
        max(model_right - model_left, 0.0)
        if np.isfinite(model_left) and np.isfinite(model_right)
        else float("nan")
    )
    model_center = float(params[0])
    positive_steps = np.diff(t)
    positive_steps = positive_steps[np.isfinite(positive_steps) & (positive_steps > 0.0)]
    cadence = float(np.median(positive_steps)) if positive_steps.size else float("nan")
    cadence_floor = max(cadence if np.isfinite(cadence) else 0.0, 1.0e-12)
    model_width_cadences = (
        float(model_width / cadence_floor) if np.isfinite(model_width) else float("nan")
    )
    model_active = model_excess >= max(0.05 * model_peak, 1.0e-30)
    model_censored = bool(
        np.any(model_active)
        and (model_active[0] or model_active[-1])
    )

    # The duration branches use an observed FWHM whenever possible.  That is
    # the quantity that matters for whether a light curve looks short or long
    # to the survey, rather than a potentially degenerate PSPL tE.  A seasonal
    # gap can make that FWHM unresolved; in that case use a clearly labelled
    # PSPL timescale fallback solely to decide which inexpensive exact probe to
    # run.  It is never reported as an observed FWHM.
    observed_fwhm = ObservedSignalScale.invalid(
        source="observed_magnification_fwhm",
        reason="fit_has_no_flux",
    )
    flux = getattr(fit, "flux", None)
    if flux is not None:
        flux_array = np.asarray(flux, dtype=float).reshape(-1)
        if flux_array.size == time.size:
            observed_fwhm = measure_observed_magnification_fwhm(
                time,
                flux_array,
                center=float(params[0]),
                valid_mask=valid,
                flux_err=ferr,
                source="observed_magnification_fwhm",
            )
    if observed_fwhm.valid and np.isfinite(observed_fwhm.half_width):
        event_width = max(2.0 * float(observed_fwhm.half_width), 0.0)
        event_width_source = "observed_fwhm"
    else:
        event_width = max(0.5 * abs(float(params[1])), 0.0)
        event_width_source = "pspl_tE_half_fallback"

    residual_peak_z = float(np.nanmax(np.abs(z))) if z.size else 0.0
    floor = float(cfg.residual_sigma)
    residual_excess = np.maximum(np.abs(z) - floor, 0.0)
    residual_weights = np.square(residual_excess)
    raw_support = residual_weights > 0.0
    support = _coherent_support_mask(
        t,
        raw_support,
        cadence=cadence,
        min_run=2,
    )
    residual_weights[~support] = 0.0
    residual_support_points = int(np.count_nonzero(support))
    if residual_support_points >= 2:
        cap = float(np.nanpercentile(residual_weights[support], 95.0))
        if np.isfinite(cap) and cap > 0.0:
            residual_weights = np.minimum(residual_weights, cap)
    residual_left, residual_right, residual_weight_total = _weighted_interval(
        t,
        residual_weights,
        low=cfg.residual_low_quantile,
        high=cfg.residual_high_quantile,
    )
    residual_width = (
        max(residual_right - residual_left, 0.0)
        if np.isfinite(residual_left) and np.isfinite(residual_right)
        else 0.0
    )
    _, residual_center_right, _ = _weighted_interval(
        t,
        residual_weights,
        low=0.50,
        high=0.50,
    )
    residual_center = (
        float(residual_center_right)
        if np.isfinite(residual_center_right)
        else float("nan")
    )
    residual_width_cadences = float(residual_width / cadence_floor)
    residual_censored = bool(
        residual_support_points > 0
        and (support[0] or support[-1])
    )
    point_residual_evidence = (
        float(1.0 - np.exp(-np.sqrt(max(residual_weight_total, 0.0)) / 3.0))
        if residual_weight_total > 0.0
        else 0.0
    )
    residual_model_width_ratio = (
        float(residual_width / max(model_width, 2.0 * cadence_floor))
        if np.isfinite(model_width)
        else float("nan")
    )

    profile_width, profile_support_fraction, profile_effective_bins, _, profile_evidence = (
        _profile_residual_morphology(
            t,
            z,
            # The profile is a broad-support detector, so it may use a lower
            # floor than the point-level coherent-run detector.  A median over
            # a bin suppresses isolated Gaussian excursions at this level.
            floor=max(1.0, 0.5 * floor),
            n_bins=cfg.profile_bins,
        )
    )
    (
        block_width,
        block_support_fraction,
        block_effective_bins,
        block_evidence,
        _block_excess,
    ) = _signed_block_residual_morphology(
        t,
        z,
        n_bins=cfg.profile_bins,
        clip_sigma=cfg.parallax_block_clip_sigma,
    )
    residual_evidence = max(point_residual_evidence, profile_evidence)
    short_score = _decreasing_ramp(
        event_width,
        cfg.fspl_short_days,
        cfg.fspl_short_days_soft,
    )

    # Signed FSPL topology: negative outer wings, positive shoulders, and a
    # negative centre.  The support mask excludes weak/isolated points, while
    # the run-based score allows the five lobes to have unequal spacing.
    fspl_shape_score = _fspl_signed_support_topology(
        t,
        z,
        support,
        t0=model_center,
        residual_center=residual_center,
        residual_width=residual_width,
        cadence=cadence,
        shape_sigma=cfg.fspl_shape_sigma,
    )
    # Shape is useful only when duration has not already selected an automatic
    # short/long probe.  This protects the middle range without turning an
    # arbitrary narrow residual in a very long event into an FSPL request.
    intermediate_duration_score = float(
        np.clip(
            min(
                _ramp(event_width, cfg.fspl_short_days, 2.0 * cfg.fspl_short_days),
                _decreasing_ramp(
                    event_width,
                    cfg.parallax_long_days_soft,
                    cfg.parallax_long_days,
                ),
            ),
            0.0,
            1.0,
        )
    )
    fspl_residual_score = float(
        np.clip(fspl_shape_score * intermediate_duration_score, 0.0, 1.0)
    )
    fspl_score = float(np.clip(max(short_score, fspl_residual_score), 0.0, 1.0))

    parallax_long_score = _ramp(
        event_width,
        cfg.parallax_long_days_soft,
        cfg.parallax_long_days,
    )
    residual_event_width_ratio = 0.0
    if (
        event_width_source == "observed_fwhm"
        and not model_censored
        and not residual_censored
        and np.isfinite(event_width)
        and event_width > 0.0
    ):
        residual_event_width_ratio = float(residual_width / event_width)

    broad_width = max(residual_width, profile_width)
    broad_days_score = _ramp(
        broad_width,
        cfg.parallax_broad_days_soft,
        cfg.parallax_broad_days,
    )
    broad_ratio_score = _ramp(
        residual_model_width_ratio,
        cfg.parallax_broad_ratio_soft,
        cfg.parallax_broad_ratio,
    )
    occupancy_score = float(
        np.clip((profile_effective_bins - 1.0) / 4.0, 0.0, 1.0)
    )
    profile_broad_score = float(
        np.clip(max(broad_days_score, broad_ratio_score)
                * (0.5 + 0.5 * occupancy_score), 0.0, 1.0)
    ) * residual_evidence
    block_width_ratio = (
        float(block_width / max(model_width, 2.0 * cadence_floor))
        if np.isfinite(model_width)
        else float("nan")
    )
    block_days_score = _ramp(
        block_width,
        cfg.parallax_broad_days_soft,
        cfg.parallax_broad_days,
    )
    block_ratio_score = _ramp(
        block_width_ratio,
        cfg.parallax_broad_ratio_soft,
        cfg.parallax_broad_ratio,
    )
    block_occupancy_score = _ramp(
        block_effective_bins,
        cfg.parallax_block_effective_bins_soft,
        cfg.parallax_block_effective_bins_hard,
    )
    block_evidence_score = _ramp(
        block_evidence,
        cfg.parallax_block_evidence_soft,
        cfg.parallax_block_evidence_hard,
    )
    parallax_block_score = float(
        np.clip(
            max(block_days_score, block_ratio_score)
            * block_occupancy_score
            * block_evidence_score,
            0.0,
            1.0,
        )
    )
    # Keep the old point/profile branch for strong broad residuals, but let
    # the signed block branch carry weak residuals that accumulate over time.
    parallax_broad_score = float(
        np.clip(max(profile_broad_score, parallax_block_score), 0.0, 1.0)
    )
    strong_amplitude = _ramp(residual_peak_z, 5.0, 12.0)
    parallax_event_scale_score = float(
        np.clip(
            _ramp(
                residual_event_width_ratio,
                cfg.parallax_event_scale_ratio_soft,
                cfg.parallax_event_scale_ratio,
            )
            * strong_amplitude
            * residual_evidence,
            0.0,
            1.0,
        )
    )
    parallax_weak_broad_score = parallax_block_score
    parallax_strong_broad_score = float(
        np.clip(
            parallax_broad_score * strong_amplitude,
            0.0,
            1.0,
        )
    )
    parallax_residual_score = float(
        np.clip(
            max(parallax_weak_broad_score, parallax_strong_broad_score)
            * intermediate_duration_score,
            0.0,
            1.0,
        )
    )
    parallax_score = float(
        np.clip(
            max(
                parallax_long_score,
                parallax_residual_score,
                parallax_event_scale_score,
            ),
            0.0,
            1.0,
        )
    )
    return EffectMorphologyScores(
        model_width=float(model_width),
        model_width_cadences=float(model_width_cadences),
        model_center=float(model_center),
        residual_width=float(residual_width),
        residual_width_cadences=float(residual_width_cadences),
        residual_center=float(residual_center),
        residual_model_width_ratio=float(residual_model_width_ratio),
        residual_peak_z=float(residual_peak_z),
        residual_evidence=float(np.clip(residual_evidence, 0.0, 1.0)),
        residual_support_points=residual_support_points,
        residual_profile_support_fraction=float(profile_support_fraction),
        residual_profile_effective_bins=float(profile_effective_bins),
        model_censored=model_censored,
        residual_censored=residual_censored,
        event_width=float(event_width),
        event_width_source=event_width_source,
        fspl_short_score=float(np.clip(short_score, 0.0, 1.0)),
        fspl_shape_score=float(np.clip(fspl_shape_score, 0.0, 1.0)),
        fspl_residual_score=fspl_residual_score,
        fspl_score=fspl_score,
        parallax_long_score=float(np.clip(parallax_long_score, 0.0, 1.0)),
        parallax_broad_score=float(np.clip(parallax_broad_score, 0.0, 1.0)),
        parallax_weak_broad_score=parallax_weak_broad_score,
        parallax_strong_broad_score=parallax_strong_broad_score,
        parallax_residual_score=parallax_residual_score,
        intermediate_duration_score=intermediate_duration_score,
        parallax_score=parallax_score,
        residual_block_width=float(block_width),
        residual_block_width_ratio=float(block_width_ratio),
        residual_block_support_fraction=float(block_support_fraction),
        residual_block_effective_bins=float(block_effective_bins),
        residual_block_evidence=float(block_evidence),
        parallax_block_score=parallax_block_score,
        residual_event_width_ratio=residual_event_width_ratio,
        parallax_event_scale_score=parallax_event_scale_score,
    )


def _central_symmetry(
    time: np.ndarray,
    residual: np.ndarray,
    *,
    t0: float,
    half_width: float,
    valid_mask: np.ndarray,
) -> float:
    """Measure whether a central residual has the even morphology of FSPL.

    The comparison is made at matched distances on the two sides of ``t0``.
    A smooth same-sign swelling scores near one; a one-sided peak, dip/peak
    pair, or caustic structure scores near zero.
    """
    t = np.asarray(time, dtype=float)
    z = np.asarray(residual, dtype=float)
    use = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(t)
        & np.isfinite(z)
        & (np.abs(t - float(t0)) <= max(float(half_width), 1.0e-12))
    )
    left = np.flatnonzero(use & (t < t0))
    right = np.flatnonzero(use & (t > t0))
    if left.size < 4 or right.size < 4:
        return 0.0
    left_x = (t0 - t[left])[::-1]
    left_z = z[left][::-1]
    right_x = t[right] - t0
    right_z = z[right]
    radius_max = min(float(left_x[-1]), float(right_x[-1]))
    if radius_max <= 0.0:
        return 0.0
    radius = np.linspace(0.0, radius_max, min(128, left.size, right.size))
    lhs = np.interp(radius, left_x, left_z)
    rhs = np.interp(radius, right_x, right_z)
    denominator = float(np.sum(lhs * lhs + rhs * rhs))
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(1.0 - np.sum(np.square(lhs - rhs)) / denominator, 0.0, 1.0))


def _fspl_signed_topology(
    time: np.ndarray,
    residual: np.ndarray,
    *,
    t0: float,
    t_star: float,
    valid_mask: np.ndarray,
) -> dict[str, float | int | bool]:
    """Measure the PSPL-residual topology of a finite source crossing."""
    t = np.asarray(time, dtype=float)
    z = np.asarray(residual, dtype=float)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(t) & np.isfinite(z)
    radius = np.abs(t - float(t0))
    scale = max(float(t_star), 1.0e-12)
    core = valid & (radius <= 0.5 * scale)
    left = valid & (t < t0) & (radius > 0.5 * scale) & (radius <= 1.5 * scale)
    right = valid & (t > t0) & (radius > 0.5 * scale) & (radius <= 1.5 * scale)

    def mean(mask: np.ndarray) -> float:
        return float(np.mean(z[mask])) if np.any(mask) else float("nan")

    core_mean = mean(core)
    left_mean = mean(left)
    right_mean = mean(right)
    valid_shape = bool(
        np.count_nonzero(core) >= 4
        and np.count_nonzero(left) >= 4
        and np.count_nonzero(right) >= 4
        and core_mean <= -3.0
        and left_mean > 0.0
        and right_mean > 0.0
    )
    partial_shape = bool(
        np.count_nonzero(core) >= 4
        and core_mean <= -3.0
        and (
            (
                np.count_nonzero(left) >= 4
                and left_mean > 0.0
                and np.count_nonzero(right) == 0
            )
            or (
                np.count_nonzero(right) >= 4
                and right_mean > 0.0
                and np.count_nonzero(left) == 0
            )
        )
    )
    return {
        "core_mean_z": core_mean,
        "left_shoulder_mean_z": left_mean,
        "right_shoulder_mean_z": right_mean,
        "core_points": int(np.count_nonzero(core)),
        "left_shoulder_points": int(np.count_nonzero(left)),
        "right_shoulder_points": int(np.count_nonzero(right)),
        "valid": valid_shape,
        "partial": partial_shape,
    }


def _fspl_sparse_high_snr_topology(
    topology: dict[str, float | int | bool],
    *,
    symmetry: float,
    template_explained_fraction: float,
) -> bool:
    """Accept a sparsely sampled but unambiguous signed FSPL peak."""
    shoulder_values = np.asarray(
        [
            topology.get("left_shoulder_mean_z", np.nan),
            topology.get("right_shoulder_mean_z", np.nan),
        ],
        dtype=float,
    )
    return bool(
        symmetry >= 0.95
        and template_explained_fraction >= 0.20
        and int(topology.get("core_points", 0)) >= 2
        and int(topology.get("left_shoulder_points", 0)) >= 2
        and int(topology.get("right_shoulder_points", 0)) >= 2
        and float(topology.get("core_mean_z", 0.0)) <= -5.0
        and np.all(np.isfinite(shoulder_values))
        and np.all(shoulder_values >= 3.0)
    )


def _candidate_from_template(
    *,
    effect: str,
    time: np.ndarray,
    z: np.ndarray,
    nuisance_jacobian: np.ndarray,
    template: np.ndarray,
    seed_parameters: Optional[np.ndarray],
    best_template_or_direction: Optional[np.ndarray],
    compact_mask: np.ndarray,
    subset_masks: Sequence[np.ndarray],
    rtol: float,
    max_compact_span: float,
    min_coverage: float,
    planet_mask: Optional[np.ndarray] = None,
) -> EffectCandidate:
    all_mask = np.isfinite(z) & np.isfinite(template) & np.isfinite(time)
    full = _projected_score(z, template, nuisance_jacobian, all_mask, rtol=rtol)
    without = _projected_score(
        z,
        template,
        nuisance_jacobian,
        all_mask & ~compact_mask,
        rtol=rtol,
    )
    planet = _validated_mask(planet_mask, time.size, "planet_mask")
    without_planet = _projected_score(
        z,
        template,
        nuisance_jacobian,
        all_mask & ~planet,
        rtol=rtol,
    )
    profile_peak = (
        float(np.nanmax(np.abs(full.fitted[all_mask])))
        if np.any(all_mask)
        else 0.0
    )
    observed_scale = measure_observed_signal_scale(
        time,
        full.fitted,
        valid_mask=all_mask,
        threshold=max(1.0e-3, 0.05 * profile_peak),
        source=f"{effect}_profile",
    )
    subset_rows: list[dict[str, object]] = []
    for index, mask in enumerate(subset_masks):
        use = all_mask & mask
        if np.count_nonzero(use) < max(3, nuisance_jacobian.shape[1] + 1):
            subset_rows.append({"name": f"subset_{index}", "valid": False, "reason": "too_few_points"})
            continue
        subset = _projected_score(z, template, nuisance_jacobian, use, rtol=rtol)
        valid_subset = bool(
            subset.rank > 0
            and subset.information >= max(full.information * 1.0e-3, 1.0e-30)
            and np.isfinite(subset.score)
        )
        subset_rows.append(
            {
                "name": f"subset_{index}",
                "n_points": int(np.count_nonzero(use)),
                "score": float(subset.score),
                "information": float(subset.information),
                "normalized_score": float(subset.score / max(subset.information, 1.0e-30)),
                "normalized_amplitude": float(abs(subset.coefficient) * np.sqrt(max(subset.information, 0.0))),
                "coefficient": float(subset.coefficient),
                "direction": np.asarray([subset.coefficient], dtype=float),
                "coverage": float(np.count_nonzero(subset.support & use) / max(np.count_nonzero(use), 1)),
                "unmatched_energy": float(subset.unmatched_energy),
                "valid": valid_subset,
                "reason": "ok" if valid_subset else "insufficient_subset_information",
            }
        )
    subset_scores = tuple(float(row.get("score", 0.0)) for row in subset_rows)
    support_count = int(np.count_nonzero(full.support))
    coverage = float(support_count / max(np.count_nonzero(all_mask), 1))
    if seed_parameters is not None and len(seed_parameters) >= 4:
        seed = np.asarray(seed_parameters, dtype=float)
        t0, tE, u0 = float(seed[0]), abs(float(seed[1])), abs(float(seed[2]))
        rho = float(np.exp(seed[3])) if seed[3] < 0.0 else float(seed[3])
        if observed_scale.valid:
            # Morphology is measured in observed time, not from the
            # ``tE*u0`` or ``rho*tE`` parameter products.  Keep a cadence-sized
            # floor so sparse events do not collapse to one sample.
            cadence = (
                observed_scale.cadence
                if np.isfinite(observed_scale.cadence)
                else 0.0
            )
            width = max(observed_scale.half_width, cadence, 1.0e-12)
            topology_half_width = max(0.35 * width, cadence, 1.0e-12)
            t0 = float(observed_scale.t_center)
        else:
            # Compatibility fallback for a detector with too little usable
            # residual support.  A valid observed scale is required for an
            # automatic physical classification below.
            width = max(3.0 * rho * tE, 0.25 * u0 * tE, 1.0e-12)
            topology_half_width = max(3.0 * rho * tE, 1.0e-12)
        central = np.abs(time - t0) <= width
        left = central & (time <= t0)
        right = central & (time >= t0)
        left_coverage = float(np.count_nonzero(full.support & left) / max(np.count_nonzero(left), 1))
        right_coverage = float(np.count_nonzero(full.support & right) / max(np.count_nonzero(right), 1))
        coverage = min(coverage, left_coverage, right_coverage)
        subset_rows.extend(
            [
                {"name": "peak_left", "coverage": left_coverage, "n_points": int(np.count_nonzero(left)), "valid": bool(np.count_nonzero(left) > 0)},
                {"name": "peak_right", "coverage": right_coverage, "n_points": int(np.count_nonzero(right)), "valid": bool(np.count_nonzero(right) > 0)},
            ]
        )
        symmetry = _central_symmetry(
            time,
            z,
            t0=t0,
            half_width=width,
            # FSPL is itself a central anomaly. The known anomaly mask is a
            # competing-planet label, not an exclusion mask for this
            # morphology measurement.
            valid_mask=all_mask,
        )
        topology = _fspl_signed_topology(
            time,
            z,
            t0=t0,
            t_star=topology_half_width,
            valid_mask=all_mask,
        )
        template_explained_fraction = float(
            full.score
            / max(full.score + full.unmatched_energy, 1.0e-30)
        )
        shoulder_values = np.asarray(
            [
                topology.get("left_shoulder_mean_z", np.nan),
                topology.get("right_shoulder_mean_z", np.nan),
            ],
            dtype=float,
        )
        # Roman can resolve an extremely narrow finite-source crossing with
        # only two samples in each signed region. Requiring four samples then
        # turns the canonical central-dip/two-positive-shoulder topology into
        # a compact "planet" block. Keep this exception deliberately strict:
        # both shoulders must be independently significant, the central dip
        # strong, and the full peak highly symmetric.
        sparse_high_snr_topology = _fspl_sparse_high_snr_topology(
            topology,
            symmetry=symmetry,
            template_explained_fraction=template_explained_fraction,
        )
        fspl_shape_ok = bool(
            observed_scale.valid
            and not observed_scale.censored
            and symmetry >= 0.95
            and template_explained_fraction >= 0.20
            and (topology["valid"] or sparse_high_snr_topology)
        )
        fspl_flattened_peak = bool(
            observed_scale.valid
            and not observed_scale.censored
            and symmetry >= 0.95
            and template_explained_fraction >= 0.40
            and np.all(np.isfinite(shoulder_values))
            and float(topology.get("core_mean_z", 0.0)) <= -5.0
            and np.all(shoulder_values < 0.0)
            and abs(float(topology.get("core_mean_z", 0.0)))
            >= 1.5 * float(np.max(np.abs(shoulder_values)))
        )
        fspl_partial = bool(
            symmetry >= 0.95
            and template_explained_fraction >= 0.20
            and topology["partial"]
        )
        subset_rows.append(
            {
                "name": "fspl_morphology",
                "central_symmetry": symmetry,
                "template_explained_fraction": template_explained_fraction,
                "signed_template_coefficient": float(full.coefficient),
                **topology,
                "valid": fspl_shape_ok or fspl_flattened_peak,
                "sparse_high_snr": sparse_high_snr_topology,
                "reason": (
                    "sparse_high_snr_central_dip_with_two_shoulders"
                    if sparse_high_snr_topology
                    else "central_dip_with_two_shoulders"
                    if fspl_shape_ok
                    else "symmetric_flattened_peak"
                    if fspl_flattened_peak
                    else "non_fspl_peak_shape"
                ),
            }
        )
    else:
        symmetry = float("nan")
        fspl_shape_ok = False
        fspl_partial = False
        fspl_flattened_peak = False
    reasons: list[str] = []
    if full.rank <= 0:
        reasons.append("rank_deficient")
    if not np.isfinite(full.condition_number) or full.condition_number > 1.0e10:
        reasons.append("ill_conditioned")
    if coverage < float(min_coverage):
        reasons.append("insufficient_coverage")
    if full.score <= 0.0:
        reasons.append("non_positive_score")
    if not observed_scale.valid:
        reasons.append("signal_scale_unmeasurable")
    elif observed_scale.censored:
        reasons.append("signal_scale_censored")
    if compact_mask.any() and full.score > 0.0 and without.score < 0.5 * full.score:
        reasons.append("compact_block_dominated")
    planet_overlap = _energy_overlap(full.fitted, planet)
    planet_retention = float(
        without_planet.score / max(full.score, 1.0e-30)
    ) if full.score > 0.0 else 0.0
    if planet.any() and (planet_retention < 0.5 or planet_overlap > 0.35):
        reasons.append("planet_morphology_dominated")
    if np.isfinite(symmetry) and not (fspl_shape_ok or fspl_flattened_peak):
        reasons.append("non_fspl_peak_shape")
    if fspl_partial:
        reasons.append("fspl_one_sided_coverage")
    stability = _direction_stability(subset_rows, np.asarray([full.coefficient]))
    if not any(bool(row.get("valid", False)) for row in subset_rows):
        stability = 0.0
    if stability < 0.25:
        reasons.append("subset_unstable")
    if not reasons:
        reasons.append("physical_support_available")
    return EffectCandidate(
        effect=effect,
        score=float(full.score),
        score_without_compact_blocks=float(without.score),
        effective_rank=int(full.rank),
        condition_number=float(full.condition_number),
        coverage=coverage,
        max_point_influence=float(full.point_influence),
        max_block_influence=_block_influence(time, z, full.fitted, max_span=max_compact_span),
        subset_stability=stability,
        best_template_or_direction=best_template_or_direction,
        seed_parameters=seed_parameters,
        reason_codes=tuple(reasons),
        subset_scores=subset_scores,
        subset_diagnostics=tuple(subset_rows),
        compact_block_mask=np.asarray(compact_mask, dtype=bool) | planet,
        score_without_planet=float(without_planet.score),
        planet_overlap=planet_overlap,
        morphology=(
            "fspl_even_peak"
            if fspl_shape_ok
            else "fspl_flattened_peak"
            if fspl_flattened_peak
            else "fspl_partial_peak"
            if fspl_partial
            else "planet_like"
            if (
                "planet_morphology_dominated" in reasons
                and without_planet.score < 25.0
            )
            else "mixed_or_planet"
            if "planet_morphology_dominated" in reasons
            else "ambiguous"
        ),
        observed_signal_scale=observed_scale,
    )


def _time_subsets(time: np.ndarray) -> tuple[np.ndarray, ...]:
    n = time.size
    if n < 4:
        return (np.ones(n, dtype=bool),)
    order = np.argsort(time)
    masks = []
    for lo, hi in ((0, n // 2), (n // 2, n), (0, max(1, n // 3)), (2 * n // 3, n)):
        mask = np.zeros(n, dtype=bool)
        mask[order[lo:hi]] = True
        masks.append(mask)
    return tuple(masks)


def _named_time_subsets(
    time: np.ndarray,
    seed_parameters: Optional[np.ndarray] = None,
    observed_scale: Optional[ObservedSignalScale] = None,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Return physically interpretable, ordered subsets."""
    n = time.size
    order = np.argsort(time)
    if n < 4:
        return (("full", np.ones(n, dtype=bool)),)
    cut = max(1, n // 2)
    masks = []
    for name, lo, hi in (
        ("pre", 0, cut),
        ("post", cut, n),
        ("early_wing", 0, max(1, n // 3)),
        ("late_wing", min(n - 1, 2 * n // 3), n),
    ):
        mask = np.zeros(n, dtype=bool)
        mask[order[lo:hi]] = True
        masks.append((name, mask))
    if observed_scale is not None and observed_scale.valid:
        masks.extend(
            [
                ("pre_event_wing", time < float(observed_scale.t_left)),
                ("post_event_wing", time > float(observed_scale.t_right)),
            ]
        )
    elif seed_parameters is not None and np.asarray(seed_parameters).size >= 3:
        t0, tE, u0 = (
            float(value)
            for value in np.asarray(seed_parameters, dtype=float).reshape(-1)[:3]
        )
        peak_half_width = max(abs(tE) * max(abs(u0), 0.10), 0.5)
        masks.extend(
            [
                ("pre_event_wing", time < t0 - peak_half_width),
                ("post_event_wing", time > t0 + peak_half_width),
            ]
        )
    return tuple(masks)


def parallax_score_test(
    time: np.ndarray,
    standardized_residual: np.ndarray,
    nuisance_jacobian: np.ndarray,
    parallax_jacobian: np.ndarray,
    *,
    effect: str = "annual_parallax",
    seed_parameters: Optional[np.ndarray] = None,
    compact_mask: Optional[np.ndarray] = None,
    compact_sigma: float = 5.0,
    compact_max_blocks: int = 1,
    compact_max_span: float = 2.0,
    projection_rtol: float = 1.0e-10,
    min_coverage: float = 0.20,
    planet_mask: Optional[np.ndarray] = None,
) -> EffectCandidate:
    """Run the projected linear parallax score test.

    ``parallax_jacobian`` must already be in standardized-residual units, and
    should contain the derivatives with respect to the two parallax
    components at the null model.  This low-level form is useful for unit
    tests and for annual and spacecraft geometry alike.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    z = np.asarray(standardized_residual, dtype=float).reshape(-1)
    H = _as_2d(parallax_jacobian, t.size)
    J = _as_2d(nuisance_jacobian, t.size)
    if z.size != t.size:
        raise ValueError("time and standardized_residual must have the same length.")
    if H.shape[1] == 0:
        raise ValueError("parallax_jacobian must have at least one column.")
    if compact_mask is None:
        gap = float(np.nanpercentile(np.diff(np.sort(t)), 95)) * 5.0 if t.size > 2 else None
        compact = find_compact_blocks(
            t,
            z,
            sigma=compact_sigma,
            max_blocks=compact_max_blocks,
            max_span=compact_max_span,
            max_gap=gap,
        )
    else:
        compact = np.asarray(compact_mask, dtype=bool).reshape(-1)
        if compact.size != t.size:
            raise ValueError("compact_mask must have the same length as time.")
    planet = _validated_mask(planet_mask, t.size, "planet_mask")

    # The score test is the sum over the two projected tangent directions.
    all_mask = np.isfinite(t) & np.isfinite(z) & np.all(np.isfinite(H), axis=1)
    indices = np.flatnonzero(all_mask)
    q, nuisance_diag = _orthonormal_basis(J[indices], projection_rtol)
    zp = z[indices] - q @ (q.T @ z[indices])
    Hp = H[indices] - q @ (q.T @ H[indices])
    gram = Hp.T @ Hp
    b = Hp.T @ zp
    covariance = np.linalg.pinv(gram, rcond=projection_rtol)
    beta = covariance @ b
    fitted = np.zeros_like(z)
    fitted[indices] = Hp @ beta
    score = float(b @ beta)
    projected_residual = np.full_like(z, np.nan)
    projected_residual[indices] = zp
    support_center = (
        float(np.asarray(seed_parameters, dtype=float).reshape(-1)[0])
        if seed_parameters is not None
        and np.asarray(seed_parameters, dtype=float).size >= 1
        else None
    )
    parallax_support = measure_parallax_support(
        t,
        projected_residual,
        center=support_center,
        valid_mask=all_mask & ~planet,
        n_bins=96,
        clip_sigma=5.0,
    )
    energy = fitted * fitted
    observed_scale = measure_observed_signal_scale(
        t,
        fitted,
        valid_mask=all_mask,
        threshold=max(
            1.0e-3,
            0.05 * float(np.nanmax(np.abs(fitted[all_mask])))
            if np.any(all_mask)
            else 1.0e-3,
        ),
        source=f"{effect}_profile",
    )
    max_point = float(np.max(energy) / np.sum(energy)) if np.sum(energy) > 0 else 0.0
    support = np.abs(fitted) >= max(float(np.max(np.abs(fitted))) * 1.0e-3, 1.0e-12)
    coverage = float(np.count_nonzero(support) / max(indices.size, 1))
    def matrix_score(mask: np.ndarray) -> float:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return 0.0
        qs, _ = _orthonormal_basis(J[idx], projection_rtol)
        zps = z[idx] - qs @ (qs.T @ z[idx])
        hps = H[idx] - qs @ (qs.T @ H[idx])
        gs = hps.T @ hps
        bs = hps.T @ zps
        return float(bs @ (np.linalg.pinv(gs, rcond=projection_rtol) @ bs))

    without_score = matrix_score(all_mask & ~compact)
    without_planet_score = matrix_score(all_mask & ~planet)
    h_singular = np.linalg.svd(Hp, compute_uv=False) if Hp.size else np.empty(0)
    h_cutoff = projection_rtol * max(float(h_singular[0]), 1.0) if h_singular.size else np.inf
    h_nonzero = h_singular[h_singular > h_cutoff]
    effective_rank = int(h_nonzero.size)
    condition_number = float(h_nonzero[0] / h_nonzero[-1]) if h_nonzero.size else float("inf")
    full_information = float(np.trace(gram))
    subset_rows: list[dict[str, object]] = []
    for name, mask in _named_time_subsets(
        t,
        seed_parameters,
        observed_scale=observed_scale,
    ):
        use = all_mask & mask & ~planet
        if np.count_nonzero(use) < max(3, J.shape[1] + 1):
            subset_rows.append({"name": name, "valid": False, "reason": "too_few_points"})
            continue
        idx = np.flatnonzero(use)
        qs, _ = _orthonormal_basis(J[idx], projection_rtol)
        zps = z[idx] - qs @ (qs.T @ z[idx])
        hps = H[idx] - qs @ (qs.T @ H[idx])
        gs = hps.T @ hps
        bs = hps.T @ zps
        subset_covariance = np.linalg.pinv(gs, rcond=projection_rtol)
        subset_beta = subset_covariance @ bs
        subset_score = float(bs @ subset_beta)
        singular = np.linalg.svd(hps, compute_uv=False) if hps.size else np.empty(0)
        cutoff = projection_rtol * max(float(singular[0]), 1.0) if singular.size else np.inf
        nonzero = singular[singular > cutoff]
        subset_rank = int(nonzero.size)
        subset_condition = float(nonzero[0] / nonzero[-1]) if nonzero.size else float("inf")
        subset_information = float(np.trace(gs))
        subset_direction = subset_beta / max(float(np.linalg.norm(subset_beta)), 1.0e-30)
        valid = bool(
            subset_rank == effective_rank
            and subset_information >= max(full_information * 1.0e-3, 1.0e-30)
            and np.isfinite(subset_score)
        )
        subset_rows.append(
            {
                "name": name,
                "n_points": int(idx.size),
                "score": subset_score,
                "information": subset_information,
                "normalized_score": float(subset_score / max(subset_information, 1.0e-30)),
                "normalized_amplitude": float(np.sqrt(max(subset_score, 0.0) / max(subset_information, 1.0e-30))),
                "direction": np.asarray(subset_direction, dtype=float),
                "effective_rank": subset_rank,
                "condition_number": subset_condition,
                "valid": valid,
                "reason": "ok" if valid else "insufficient_subset_information",
            }
        )
    subset_rows.append(
        {
            "name": "without_compact_blocks",
            "score": float(without_score),
            "information": full_information,
            "normalized_score": float(without_score / max(full_information, 1.0e-30)),
            "retained_fraction": float(without_score / max(score, 1.0e-30)) if score > 0 else 0.0,
            "valid": bool(without_score >= 0.5 * score if score > 0 else False),
            "reason": "ok" if without_score >= 0.5 * score else "compact_block_dominated",
        }
    )
    direction = beta / max(float(np.linalg.norm(beta)), 1.0e-30)
    for row in subset_rows:
        if "direction" not in row and row.get("name") != "without_compact_blocks":
            row["direction"] = np.asarray(direction, dtype=float)
    subset_scores = tuple(float(row.get("score", 0.0)) for row in subset_rows if "score" in row)
    stability = _direction_stability(subset_rows, direction)
    wing_rows = {
        str(row.get("name")): row
        for row in subset_rows
        if row.get("name") in {"pre_event_wing", "post_event_wing"}
    }
    wing_coherent = False
    if len(wing_rows) == 2 and all(
        bool(row.get("valid", False)) for row in wing_rows.values()
    ):
        wing_directions = [
            np.asarray(row["direction"], dtype=float)
            for row in wing_rows.values()
        ]
        wing_coherent = bool(
            np.dot(wing_directions[0], wing_directions[1]) >= 0.5
        )
    if seed_parameters is not None and np.asarray(seed_parameters).size >= 2:
        event_tE = max(
            abs(float(np.asarray(seed_parameters).reshape(-1)[1])),
            1.0e-12,
        )
        duration_te = _weighted_span(t, energy) / event_tE
    else:
        duration_te = float("nan")
    duration = _weighted_span(t, energy)
    duration_over_signal_scale = (
        float(duration / max(observed_scale.width, 1.0e-12))
        if observed_scale.valid and observed_scale.width > 0.0
        else float("nan")
    )
    support_ok = bool(
        parallax_support.valid
        and parallax_support.effective_blocks >= 2.0
    )
    subset_rows.append(
        {
            "name": "parallax_morphology",
            "duration_over_tE": duration_te,
            "duration_over_signal_scale": duration_over_signal_scale,
            "signal_scale_points_per_width": observed_scale.points_per_width,
            "signal_scale_censored": observed_scale.censored,
            "parallax_support": parallax_support.summary_dict(),
            "wing_coherent": wing_coherent,
            "valid": bool(wing_coherent and support_ok),
            "reason": (
                "broad_coherent_distortion"
                if wing_coherent and support_ok
                else "parallax_support_unresolved"
                if not parallax_support.valid
                else "local_or_incoherent_distortion"
            ),
        }
    )
    reasons: list[str] = []
    if effective_rank < H.shape[1]:
        reasons.append("rank_deficient")
    if not np.isfinite(condition_number) or condition_number > 1.0e10:
        reasons.append("ill_conditioned")
    if coverage < float(min_coverage):
        reasons.append("insufficient_coverage")
    if score <= 0.0:
        reasons.append("non_positive_score")
    if compact.any() and score > 0.0 and without_score < 0.5 * score:
        reasons.append("compact_block_dominated")
    planet_overlap = _energy_overlap(fitted, planet)
    planet_retention = float(
        without_planet_score / max(score, 1.0e-30)
    ) if score > 0.0 else 0.0
    if planet.any() and (planet_retention < 0.5 or planet_overlap > 0.35):
        reasons.append("planet_morphology_dominated")
    if seed_parameters is not None and not wing_coherent:
        reasons.append("parallax_wings_incoherent")
    if parallax_support.censored:
        reasons.append("parallax_support_edge_touch")
    if not parallax_support.valid:
        reasons.append("parallax_support_unresolved")
    elif not support_ok:
        reasons.append("parallax_too_local")
    if parallax_support.center_gap:
        reasons.append("parallax_center_gap")
    if stability < 0.25:
        reasons.append("subset_unstable")
    if not reasons:
        reasons.append("physical_support_available")
    return EffectCandidate(
        effect=effect,
        score=score,
        score_without_compact_blocks=without_score,
        effective_rank=effective_rank,
        condition_number=condition_number,
        coverage=coverage,
        max_point_influence=max_point,
        max_block_influence=_block_influence(t, z, fitted, max_span=compact_max_span),
        subset_stability=stability,
        best_template_or_direction=np.asarray(direction, dtype=float),
        seed_parameters=None if seed_parameters is None else np.asarray(seed_parameters, dtype=float),
        reason_codes=tuple(reasons),
        subset_scores=tuple(float(x) for x in subset_scores),
        subset_diagnostics=tuple(
            {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in row.items()
            }
            for row in subset_rows
        ),
        compact_block_mask=compact | planet,
        score_without_planet=float(without_planet_score),
        planet_overlap=planet_overlap,
        morphology=(
            "parallax_coherent_wings"
            if wing_coherent and support_ok
            else "planet_like"
            if (
                "planet_morphology_dominated" in reasons
                and without_planet_score < 25.0
            )
            else "mixed_or_planet"
            if "planet_morphology_dominated" in reasons
            else "ambiguous"
        ),
        observed_signal_scale=observed_scale,
        parallax_support=parallax_support,
    )


def _pspl_nuisance_and_parallax_jacobians(
    fit,
    time: np.ndarray,
    projector,
    *,
    space: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = np.asarray(fit.params, dtype=float)[:3]
    t = np.asarray(time, dtype=float)
    A0, dA_pspl = _pspl_magnification_and_jacobian(t, p)

    # Parallax offsets are exactly linear in (piEN, piEE), so evaluating the
    # two unit directions gives the tangent without autodiff or XLA.  This is
    # both cheaper and more transparent than recompiling a shape-specific JAX
    # Jacobian for every survey event.
    if space:
        d_tau, d_beta = _space_parallax_unit_offsets_numpy(t, projector)
        is_gulls = (
            type(projector).__name__ == "GullsSpaceParallaxProjector"
        )
        earth_projector = None if is_gulls else projector.earth
    else:
        d_tau, d_beta = _earth_parallax_unit_offsets_numpy(t, projector)
        is_gulls = False
        earth_projector = projector

    t0, tE, u0 = (float(value) for value in p)
    if is_gulls:
        tau = (t - t0) / tE
    else:
        light_time = _earth_light_time_numpy(t, earth_projector)
        light_time_t0 = float(
            _earth_light_time_numpy(np.asarray([t0]), earth_projector)[0]
        )
        tau = (t + light_time - t0 - light_time_t0) / tE
    beta = np.full_like(tau, u0)
    separation = np.sqrt(tau * tau + beta * beta)
    safe_u = np.maximum(separation, 1.0e-12)
    dA_du = -8.0 / (
        safe_u * safe_u * np.power(safe_u * safe_u + 4.0, 1.5)
    )
    du_dpi = (
        tau[:, None] * d_tau + beta[:, None] * d_beta
    ) / safe_u[:, None]
    dA_pi = dA_du[:, None] * du_dpi
    fs = float(np.asarray(fit.fs))
    ferr = np.maximum(np.asarray(fit.ferr, dtype=float), 1.0e-12)
    nuisance = np.column_stack(
        [
            fs * dA_pspl / ferr[:, None],
            A0 / ferr,
            np.ones_like(ferr) / ferr,
        ]
    )
    parallax = fs * dA_pi / ferr[:, None]
    z = np.asarray(fit.residual, dtype=float) / ferr
    return z, nuisance, parallax


def _interp_uniform_numpy(
    query: np.ndarray,
    x0: float,
    step: float,
    values: np.ndarray,
) -> np.ndarray:
    q = np.atleast_1d(np.asarray(query, dtype=float))
    table = np.asarray(values, dtype=float)
    coordinate = (q - float(x0)) / float(step)
    lower = np.floor(coordinate).astype(np.int64)
    lower = np.clip(lower, 0, table.shape[0] - 2)
    weight = coordinate - lower
    shape = (weight.size,) + (1,) * (table.ndim - 1)
    return table[lower] + (table[lower + 1] - table[lower]) * weight.reshape(shape)


def _interp_linear_numpy(
    query: np.ndarray,
    grid: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    q = np.atleast_1d(np.asarray(query, dtype=float))
    x = np.asarray(grid, dtype=float)
    table = np.asarray(values, dtype=float)
    upper = np.searchsorted(x, q, side="right")
    upper = np.clip(upper, 1, x.size - 1)
    lower = upper - 1
    denominator = np.where(x[upper] != x[lower], x[upper] - x[lower], 1.0)
    weight = (q - x[lower]) / denominator
    shape = (weight.size,) + (1,) * (table.ndim - 1)
    return table[lower] + (table[upper] - table[lower]) * weight.reshape(shape)


def _light_time_corrected_numpy(
    time: np.ndarray,
    projector,
) -> np.ndarray:
    observed = np.asarray(time, dtype=float)
    emitted = observed.copy()
    rv = np.asarray(projector.rv, dtype=float)
    line_of_sight = np.asarray(projector.n_hat, dtype=float)
    for _ in range(int(projector.light_time_iters)):
        current = _interp_uniform_numpy(
            emitted, float(projector.t0), float(projector.dt), rv
        )
        delay = (
            np.sum(current[:, :3] * line_of_sight, axis=-1)
            * float(projector.au_c_day)
        )
        emitted = observed - delay
    return emitted


def _earth_light_time_numpy(time: np.ndarray, projector) -> np.ndarray:
    absolute_time = np.asarray(time, dtype=float) + float(projector.time_add)
    if projector.use_HJD:
        return np.zeros_like(absolute_time)
    rv = _interp_uniform_numpy(
        absolute_time,
        float(projector.t0),
        float(projector.dt),
        np.asarray(projector.rv, dtype=float),
    )
    return (
        np.sum(rv[:, :3] * np.asarray(projector.n_hat, dtype=float), axis=-1)
        * float(projector.au_c_day)
    )


def _earth_parallax_unit_offsets_numpy(
    time: np.ndarray,
    projector,
) -> tuple[np.ndarray, np.ndarray]:
    absolute_time = np.asarray(time, dtype=float) + float(projector.time_add)
    evaluation_time = (
        _light_time_corrected_numpy(absolute_time, projector)
        if projector.use_HJD
        else absolute_time
    )
    position = _interp_uniform_numpy(
        evaluation_time,
        float(projector.t0),
        float(projector.dt),
        np.asarray(projector.rv, dtype=float),
    )[:, :3]
    east = np.asarray(projector.sky_east, dtype=float)
    north = np.asarray(projector.sky_north, dtype=float)
    projected = -np.column_stack([position @ east, position @ north])
    displacement = -(
        np.asarray(projector.E_ref, dtype=float)[None, :]
        - projected
        + np.asarray(projector.V_ref, dtype=float)[None, :]
        * (absolute_time - float(projector.tref))[:, None]
    )
    # Columns correspond to unit piEN and unit piEE.
    d_tau = np.column_stack([displacement[:, 1], displacement[:, 0]])
    d_beta = np.column_stack([displacement[:, 0], -displacement[:, 1]])
    return d_tau, d_beta


def _space_parallax_unit_offsets_numpy(
    time: np.ndarray,
    projector,
) -> tuple[np.ndarray, np.ndarray]:
    if type(projector).__name__ == "GullsSpaceParallaxProjector":
        absolute_time = np.asarray(time, dtype=float) + float(projector.time_add)
        position = _interp_linear_numpy(
            absolute_time,
            np.asarray(projector.t, dtype=float),
            np.asarray(projector.r, dtype=float),
        )
        north = np.asarray(projector.sky_north, dtype=float)
        east = np.asarray(projector.sky_east, dtype=float)
        projected = np.column_stack([position @ north, position @ east])
        displacement = (
            projected
            - np.asarray(projector.NE_ref, dtype=float)[None, :]
            - np.asarray(projector.NE_vref, dtype=float)[None, :]
            * (absolute_time - float(projector.tref))[:, None]
        )
        d_n, d_e = displacement[:, 0], displacement[:, 1]
        return (
            np.column_stack([-d_n, -d_e]),
            np.column_stack([-d_e, d_n]),
        )

    earth_tau, earth_beta = _earth_parallax_unit_offsets_numpy(
        time, projector.earth
    )
    absolute_time = (
        np.asarray(time, dtype=float) + float(projector.earth.time_add)
    )
    satellite_position = _interp_linear_numpy(
        absolute_time,
        np.asarray(projector.sat_t, dtype=float),
        np.asarray(projector.sat_r, dtype=float),
    )
    displacement = -np.column_stack(
        [
            satellite_position @ np.asarray(projector.earth.sky_east, dtype=float),
            satellite_position @ np.asarray(projector.earth.sky_north, dtype=float),
        ]
    )
    satellite_tau = np.column_stack(
        [displacement[:, 1], displacement[:, 0]]
    )
    satellite_beta = np.column_stack(
        [displacement[:, 0], -displacement[:, 1]]
    )
    return earth_tau + satellite_tau, earth_beta + satellite_beta


def detect_parallax_from_pspl_fit(
    fit,
    projector,
    *,
    space: bool = False,
    planet_mask: Optional[np.ndarray] = None,
    morphology_scores: Optional[EffectMorphologyScores] = None,
    morphology_config: Optional[EffectMorphologyConfig] = None,
    **kwargs,
) -> EffectCandidate:
    """Build the exact observer-geometry tangent and run a parallax score test."""
    params = np.asarray(fit.params, dtype=float)
    if params.size < 3:
        raise ValueError("A PSPL fit must contain at least (t0, tE, u0).")
    z, nuisance, parallax = _pspl_nuisance_and_parallax_jacobians(
        fit,
        np.asarray(fit.time, dtype=float),
        projector,
        space=space,
    )
    candidate = parallax_score_test(
        np.asarray(fit.time, dtype=float),
        z,
        nuisance,
        parallax,
        effect="space_parallax" if space else "annual_parallax",
        seed_parameters=params[:3],
        planet_mask=planet_mask,
        **kwargs,
    )
    morphology = (
        morphology_scores
        if morphology_scores is not None
        else compute_effect_morphology_scores(fit, config=morphology_config)
    )
    return candidate.with_morphology(
        score=morphology.parallax_score,
        diagnostics=morphology.summary_dict(),
    )


@lru_cache(maxsize=1)
def _native_fspl_magnifier():
    """Return a process-local VBMicrolensing ESPL evaluator."""
    try:
        import VBMicrolensing
    except ImportError as exc:  # pragma: no cover - required package dependency
        raise ImportError(
            "VBMicrolensing>=5.5 is required for the native FSPL detector."
        ) from exc
    magnifier = VBMicrolensing.VBMicrolensing()
    magnifier.Tol = 1.0e-4
    magnifier.RelTol = 1.0e-4
    table = Path(VBMicrolensing.__file__).resolve().parent / "data" / "ESPL.tbl"
    if table.is_file():
        magnifier.LoadESPLTable(str(table))
    return magnifier


def _native_fspl_magnification(u: np.ndarray, rho: float) -> np.ndarray:
    """Evaluate an exact uniform-source curve through the native C++ backend."""
    magnifier = _native_fspl_magnifier()
    rho_safe = min(max(float(rho), 1.0e-12), ESPL_MAX_RHO)
    values = np.asarray(
        [magnifier.ESPLMag(float(value), rho_safe) for value in np.abs(u)],
        dtype=float,
    )
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise RuntimeError("VBMicrolensing returned an invalid FSPL magnification.")
    return values


def _compiled_fspl_magnification(
    u: np.ndarray,
    rho: float,
    *,
    magnification_tol: float = 1.0e-4,
    magnification_reltol: float = 1.0e-4,
) -> np.ndarray:
    """Evaluate FSPL templates through the same compiled ``ESPLMag2`` path as fitting."""
    from singlelensfitter import _vbm_cpp
    from .parallax_backend import default_espl_table_path

    if _vbm_cpp is None or not hasattr(_vbm_cpp, "fspl_magnification"):
        raise ImportError(
            "The compiled FSPL magnification backend is unavailable."
        )
    values = _vbm_cpp.fspl_magnification(
        np.asarray(u, dtype=float),
        max(float(rho), 1.0e-12),
        espl_table=default_espl_table_path(),
        tol=float(magnification_tol),
        reltol=float(magnification_reltol),
    )
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise RuntimeError("Compiled FSPL magnification is invalid.")
    return values


def _pspl_magnification_and_jacobian(
    time: np.ndarray,
    params: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return PSPL magnification and its analytic ``(t0, tE, u0)`` Jacobian."""
    t = np.asarray(time, dtype=float).reshape(-1)
    p = np.asarray(params, dtype=float).reshape(-1)
    if p.size < 3:
        raise ValueError("params must contain (t0, tE, u0).")
    t0, tE, u0 = (float(value) for value in p[:3])
    if not np.isfinite(tE) or tE <= 0.0:
        raise ValueError("PSPL tE must be positive and finite.")
    tau = (t - t0) / tE
    separation = np.sqrt(tau * tau + u0 * u0)
    safe_u = np.maximum(separation, 1.0e-12)
    magnification = (safe_u * safe_u + 2.0) / (
        safe_u * np.sqrt(safe_u * safe_u + 4.0)
    )
    dA_du = -8.0 / (
        safe_u * safe_u * np.power(safe_u * safe_u + 4.0, 1.5)
    )
    du = np.column_stack(
        [
            -tau / (safe_u * tE),
            -(tau * tau) / (safe_u * tE),
            np.full_like(safe_u, u0) / safe_u,
        ]
    )
    return magnification, dA_du[:, None] * du


def build_fspl_template_bank(
    time: np.ndarray,
    pspl_params: Sequence[float],
    *,
    rho_over_u0: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    tE_factors: Sequence[float] = (0.5, 1.0, 2.0),
    u0_signs: Sequence[float] = (-1.0, 1.0),
    N_fft: int = 1024,
    backend: str = "native",
    native_support_rho: Optional[float] = 10.0,
    native_support_floor: float = 3.0,
    magnification_tol: float = 1.0e-4,
    magnification_reltol: float = 1.0e-4,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Create a joint ``tE`` / ``rho / |u0|`` FSPL template bank.

    The returned templates are magnification differences.  Each metadata row
    is ``(tE_factor, rho_over_u0, u0_sign, rho, tE, u0)`` and can be converted
    directly to a FSPL ``(t0, tE, u0, logrho)`` seed.

    ``backend="native"`` (the default) evaluates the physical model through
    VBMicrolensing's C++ implementation and does not invoke JAX.  The
    ``backend="compiled"`` uses jacscanomaly's vectorized C++ binding and the
    same ``ESPLMag2`` path as the final FSPL fitter.  The ``"microjax"``
    backend is retained for cross-validation.  Opposite
    ``u0`` signs have identical rectilinear FSPL magnification, so each
    ``(tE, rho/|u0|)`` curve is evaluated and profiled once and then reused
    for the requested seed signs.  Native evaluation is restricted by
    default to ``u <= max(native_support_floor, native_support_rho * rho)``;
    outside that region the finite-source correction is asymptotically
    negligible and the exact PSPL value is used.  Pass
    ``native_support_rho=None`` to cross-check against full-curve evaluation.
    """
    t = np.asarray(time, dtype=float)
    p = np.asarray(pspl_params, dtype=float).reshape(-1)
    if p.size < 3:
        raise ValueError("pspl_params must contain (t0, tE, u0).")
    t0, tE0, u00 = p[:3]
    if tE0 <= 0.0:
        raise ValueError("PSPL tE must be positive.")
    backend_name = str(backend).lower()
    if backend_name not in {"compiled", "native", "microjax"}:
        raise ValueError("backend must be 'compiled', 'native', or 'microjax'.")
    u0_abs = max(abs(float(u00)), 1.0e-3)
    templates: list[np.ndarray] = []
    metadata: list[np.ndarray] = []
    for tE_factor in tE_factors:
        tE = float(tE0) * float(tE_factor)
        u = np.sqrt(((t - t0) / tE) ** 2 + u0_abs * u0_abs)
        A_pspl = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
        for ratio in rho_over_u0:
            # Match the native fitter's validated ESPL domain.  Flat or
            # weakly constrained PSPL baselines can have very large |u0|;
            # allowing rho=ratio*|u0| beyond this bound makes VBM emit one
            # diagnostic per evaluated point and carries no useful routing
            # information.
            rho = min(max(float(ratio) * u0_abs, 1.0e-6), 10.0)
            if backend_name in {"compiled", "native"}:
                if native_support_rho is None:
                    support = np.ones_like(u, dtype=bool)
                else:
                    support_limit = max(
                        float(native_support_floor),
                        float(native_support_rho) * rho,
                    )
                    support = u <= support_limit
                A_fspl = A_pspl.copy()
                if np.any(support):
                    if backend_name == "compiled":
                        A_fspl[support] = _compiled_fspl_magnification(
                            u[support],
                            rho,
                            magnification_tol=magnification_tol,
                            magnification_reltol=magnification_reltol,
                        )
                    else:
                        A_fspl[support] = _native_fspl_magnification(
                            u[support], rho
                        )
            else:
                import jax.numpy as jnp
                from .magnification import A_fspl_from_u

                A_fspl = np.asarray(
                    A_fspl_from_u(jnp.asarray(u), rho, N_fft=N_fft),
                    dtype=float,
                )
            # Profile the local PSPL source and blend once per physical curve.
            # This is equivalent to the previous least-squares solve but avoids
            # repeating it for the sign-degenerate seed.
            centered = A_pspl - np.mean(A_pspl)
            denominator = float(centered @ centered)
            if denominator <= 0.0 or not np.isfinite(denominator):
                raise RuntimeError("PSPL template profile is singular.")
            slope = float(centered @ (A_fspl - np.mean(A_fspl)) / denominator)
            profiled = A_fspl - (slope * A_pspl + np.mean(A_fspl) - slope * np.mean(A_pspl))
            for sign in u0_signs:
                u0 = float(sign) * u0_abs
                templates.append(profiled)
                metadata.append(np.asarray([tE_factor, ratio, sign, rho, tE, u0], dtype=float))
    if not templates:
        raise ValueError("FSPL template bank is empty.")
    return np.asarray(templates, dtype=float), tuple(metadata)


def detect_fspl_from_pspl_fit(
    fit,
    *,
    rho_over_u0: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    tE_factors: Sequence[float] = (0.5, 1.0, 2.0),
    u0_signs: Sequence[float] = (-1.0, 1.0),
    N_fft: int = 1024,
    backend: str = "native",
    native_support_rho: Optional[float] = 10.0,
    native_support_floor: float = 3.0,
    compact_sigma: float = 5.0,
    compact_max_blocks: int = 1,
    compact_max_span: float = 2.0,
    projection_rtol: float = 1.0e-10,
    min_coverage: float = 0.05,
    planet_mask: Optional[np.ndarray] = None,
    morphology_scores: Optional[EffectMorphologyScores] = None,
    morphology_config: Optional[EffectMorphologyConfig] = None,
) -> EffectCandidate:
    """Score a PSPL residual against a projected joint FSPL template bank."""
    morphology = (
        morphology_scores
        if morphology_scores is not None
        else compute_effect_morphology_scores(fit, config=morphology_config)
    )
    t = np.asarray(fit.time, dtype=float)
    ferr = np.maximum(np.asarray(fit.ferr, dtype=float), 1.0e-12)
    p = np.asarray(fit.params, dtype=float)[:3]
    fs = float(np.asarray(fit.fs))
    z = np.asarray(fit.residual, dtype=float) / ferr
    A0, dA = _pspl_magnification_and_jacobian(t, p)
    nuisance = np.column_stack(
        [
            fs * dA / ferr[:, None],
            A0 / ferr,
            np.ones_like(ferr) / ferr,
        ]
    )
    bank, metadata = build_fspl_template_bank(
        t,
        p,
        rho_over_u0=rho_over_u0,
        tE_factors=tE_factors,
        u0_signs=u0_signs,
        N_fft=N_fft,
        backend=backend,
        native_support_rho=native_support_rho,
        native_support_floor=native_support_floor,
    )
    compact = find_compact_blocks(
        t,
        z,
        sigma=compact_sigma,
        max_blocks=compact_max_blocks,
        max_span=compact_max_span,
    )
    standardized_bank = fs * bank / ferr[None, :]
    valid = (
        np.isfinite(t)
        & np.isfinite(z)
        & np.all(np.isfinite(nuisance), axis=1)
        & np.all(np.isfinite(standardized_bank), axis=0)
    )
    scores = _projected_template_scores(
        z,
        standardized_bank,
        nuisance,
        valid,
        rtol=projection_rtol,
    )
    best_index = int(np.argmax(scores)) if scores.size else -1
    if best_index < 0 or not np.isfinite(scores[best_index]):
        raise RuntimeError("FSPL template bank produced no finite score.")
    h_best = standardized_bank[best_index]
    seed_meta = metadata[best_index]
    seed = np.asarray([p[0], seed_meta[4], seed_meta[5], np.log(seed_meta[3])], dtype=float)
    candidate = _candidate_from_template(
        effect="fspl",
        time=t,
        z=z,
        nuisance_jacobian=nuisance,
        template=h_best,
        seed_parameters=seed,
        best_template_or_direction=seed_meta,
        compact_mask=compact,
        subset_masks=_time_subsets(t),
        rtol=projection_rtol,
        max_compact_span=compact_max_span,
        min_coverage=min_coverage,
        planet_mask=planet_mask,
    )
    return candidate.with_morphology(
        score=morphology.fspl_score,
        diagnostics=morphology.summary_dict(),
    )


def detect_physical_effects(
    fit,
    *,
    parallax_projector=None,
    space_parallax_projector=None,
    include_fspl: bool = True,
    skip_unavailable: bool = True,
    planet_mask: Optional[np.ndarray] = None,
    morphology_config: Optional[EffectMorphologyConfig] = None,
    **fspl_kwargs,
) -> tuple[EffectCandidate, ...]:
    """Run available detector-only probes against a PSPL fit.

    FSPL magnification is an optional runtime dependency in this repository.
    When ``skip_unavailable`` is true, a missing FSPL backend leaves the
    parallax detector usable and the direct FSPL function still reports the
    dependency error to callers that explicitly request it.
    """
    candidates: list[EffectCandidate] = []
    morphology_scores = (
        compute_effect_morphology_scores(fit, config=morphology_config)
        if parallax_projector is not None
        or space_parallax_projector is not None
        or include_fspl
        else None
    )
    if parallax_projector is not None:
        candidates.append(
            detect_parallax_from_pspl_fit(
                fit,
                parallax_projector,
                planet_mask=planet_mask,
                morphology_scores=morphology_scores,
            )
        )
    if space_parallax_projector is not None:
        candidates.append(
            detect_parallax_from_pspl_fit(
                fit,
                space_parallax_projector,
                space=True,
                planet_mask=planet_mask,
                morphology_scores=morphology_scores,
            )
        )
    if include_fspl:
        try:
            candidates.append(
                detect_fspl_from_pspl_fit(
                    fit,
                    planet_mask=planet_mask,
                    morphology_scores=morphology_scores,
                    **fspl_kwargs,
                )
            )
        except ImportError:
            if not skip_unavailable:
                raise
    return tuple(candidates)


__all__ = [
    "EffectCandidate",
    "EffectMorphologyConfig",
    "EffectMorphologyScores",
    "ParallaxSupport",
    "ProjectionDiagnostics",
    "build_fspl_template_bank",
    "detect_fspl_from_pspl_fit",
    "detect_parallax_from_pspl_fit",
    "detect_physical_effects",
    "compute_effect_morphology_scores",
    "find_compact_blocks",
    "measure_parallax_support",
    "parallax_score_test",
    "project_out_nuisance",
]
