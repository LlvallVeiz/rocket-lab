"""Multi-stage delta-v accounting and a simple staging optimizer.

Stage ordering convention: stages are listed **bottom first** (stage 1 is
the first to burn and be dropped).  When stage *i* burns, everything above
it -- the payload plus all upper stages, wet -- rides along as inert mass:

    m0_i = payload + sum(total mass of stages i..end)
    mf_i = m0_i - propellant_i
    dv_i = Isp_i * g0 * ln(m0_i / mf_i)
    total dv = sum(dv_i)

Structural coefficient
----------------------
For the optimizer each stage is described by a structural coefficient

    epsilon = dry_mass / (dry_mass + propellant_mass)

i.e. the dry fraction of the stage's own mass.  Given a stage delta-v
``dv_i``, a mass ``M`` riding above the stage (payload + upper stages),
``lambda = exp(dv_i / (Isp_i * g0))`` and ``epsilon``, the stage's own
mass ``S`` follows from ``lambda = (S + M) / (epsilon*S + M)``:

    S = M * (lambda - 1) / (1 - lambda * epsilon)

which is only feasible while ``lambda * epsilon < 1``, i.e.
``dv_i < -Isp_i * g0 * ln(epsilon)``.  Working from the top stage down
gives the gross (liftoff) mass for any split of a total delta-v budget
across 2-3 stages.  The optimizer grid-searches that split (with local
refinement) to minimise gross mass for a fixed payload, per-stage ``Isp``
and per-stage ``epsilon``.  This is a textbook idealised model: it ignores
gravity/drag losses, thrust sizing, residuals and margins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import G0
from .propulsion import delta_v as _delta_v


@dataclass(frozen=True)
class Stage:
    """One rocket stage.  Masses in kg, ``isp_s`` in seconds."""

    name: str
    dry_mass_kg: float
    propellant_mass_kg: float
    isp_s: float

    def __post_init__(self) -> None:
        if self.dry_mass_kg < 0 or self.propellant_mass_kg < 0:
            raise ValueError("stage masses must be >= 0")
        if self.dry_mass_kg + self.propellant_mass_kg <= 0:
            raise ValueError("a stage must have some mass")
        if self.isp_s <= 0:
            raise ValueError("isp_s must be positive")

    @property
    def total_mass_kg(self) -> float:
        return self.dry_mass_kg + self.propellant_mass_kg

    @property
    def structural_coefficient(self) -> float:
        """epsilon = dry / (dry + propellant), dimensionless in [0, 1]."""
        return self.dry_mass_kg / self.total_mass_kg

    @property
    def propellant_fraction(self) -> float:
        """propellant / (dry + propellant), dimensionless in [0, 1]."""
        return self.propellant_mass_kg / self.total_mass_kg


@dataclass(frozen=True)
class StageResult:
    """Delta-v bookkeeping for one stage of a stack."""

    name: str
    isp_s: float
    initial_mass_kg: float  # whole stack at this stage's ignition
    final_mass_kg: float  # whole stack at this stage's burnout
    mass_ratio: float
    delta_v_m_s: float
    structural_coefficient: float
    propellant_fraction: float


def stage_delta_v(stage: Stage, mass_above_kg: float) -> float:
    """Delta-v (m/s) from one stage carrying ``mass_above_kg`` above it."""
    if mass_above_kg < 0:
        raise ValueError("mass_above_kg must be >= 0")
    m0 = mass_above_kg + stage.total_mass_kg
    mf = m0 - stage.propellant_mass_kg
    return _delta_v(stage.isp_s, m0, mf)


def multistage_breakdown(
    stages: list[Stage], payload_mass_kg: float
) -> list[StageResult]:
    """Per-stage delta-v breakdown, stages listed bottom first."""
    if not stages:
        raise ValueError("at least one stage is required")
    if payload_mass_kg < 0:
        raise ValueError("payload_mass_kg must be >= 0")
    results: list[StageResult] = []
    for i, stage in enumerate(stages):
        mass_above = payload_mass_kg + sum(
            s.total_mass_kg for s in stages[i + 1 :]
        )
        m0 = mass_above + stage.total_mass_kg
        mf = m0 - stage.propellant_mass_kg
        results.append(
            StageResult(
                name=stage.name,
                isp_s=stage.isp_s,
                initial_mass_kg=m0,
                final_mass_kg=mf,
                mass_ratio=m0 / mf,
                delta_v_m_s=_delta_v(stage.isp_s, m0, mf),
                structural_coefficient=stage.structural_coefficient,
                propellant_fraction=stage.propellant_fraction,
            )
        )
    return results


def multistage_delta_v(stages: list[Stage], payload_mass_kg: float) -> float:
    """Total ideal delta-v (m/s): the sum of the per-stage delta-v values."""
    return sum(r.delta_v_m_s for r in multistage_breakdown(stages, payload_mass_kg))


def gross_mass_kg(stages: list[Stage], payload_mass_kg: float) -> float:
    """Liftoff (gross) mass: payload plus every stage, wet."""
    if payload_mass_kg < 0:
        raise ValueError("payload_mass_kg must be >= 0")
    return payload_mass_kg + sum(s.total_mass_kg for s in stages)


# --------------------------------------------------------------------------
# Staging optimizer (grid search over the delta-v split)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizedStaging:
    """Result of :func:`optimize_staging`."""

    total_delta_v_m_s: float
    payload_mass_kg: float
    stage_delta_vs_m_s: tuple[float, ...]  # bottom first
    stage_masses_kg: tuple[float, ...]  # each stage's own wet mass
    gross_mass_kg: float
    equal_split_gross_mass_kg: float


def _validate_optimizer_inputs(
    total_delta_v_m_s: float,
    payload_mass_kg: float,
    isp_s: list[float],
    epsilons: list[float],
) -> None:
    if total_delta_v_m_s <= 0:
        raise ValueError("total_delta_v_m_s must be positive")
    if payload_mass_kg <= 0:
        raise ValueError("payload_mass_kg must be positive")
    if len(isp_s) != len(epsilons):
        raise ValueError("isp_s and epsilons must have the same length")
    if not 2 <= len(isp_s) <= 3:
        raise ValueError("the optimizer supports 2 or 3 stages")
    if any(i <= 0 for i in isp_s):
        raise ValueError("every isp_s must be positive")
    if any(not 0.0 < e < 1.0 for e in epsilons):
        raise ValueError("every epsilon must lie strictly between 0 and 1")


def stage_own_mass_kg(
    delta_v_m_s: float, isp_s: float, epsilon: float, mass_above_kg: float
) -> float:
    """Own wet mass of a stage delivering ``delta_v_m_s`` under ``mass_above``.

    ``S = M * (lambda - 1) / (1 - lambda * epsilon)`` with
    ``lambda = exp(dv / (Isp * g0))``.  Raises ``ValueError`` when the
    requested delta-v is infeasible for the structural coefficient
    (``lambda * epsilon >= 1``).
    """
    if delta_v_m_s < 0 or mass_above_kg < 0:
        raise ValueError("delta_v_m_s and mass_above_kg must be >= 0")
    if isp_s <= 0 or not 0.0 < epsilon < 1.0:
        raise ValueError("isp_s must be > 0 and epsilon in (0, 1)")
    lam = math.exp(delta_v_m_s / (isp_s * G0))
    denominator = 1.0 - lam * epsilon
    if denominator <= 0:
        max_dv = -isp_s * G0 * math.log(epsilon)
        raise ValueError(
            f"delta-v {delta_v_m_s:.1f} m/s is infeasible for epsilon "
            f"{epsilon}: maximum is {max_dv:.1f} m/s"
        )
    return mass_above_kg * (lam - 1.0) / denominator


def gross_mass_for_split(
    stage_delta_vs_m_s: list[float] | tuple[float, ...],
    payload_mass_kg: float,
    isp_s: list[float],
    epsilons: list[float],
) -> tuple[float, tuple[float, ...]]:
    """Gross mass (kg) and per-stage own masses for a delta-v split.

    Splits, ``isp_s`` and ``epsilons`` are all listed bottom first; the
    sizing itself is computed top-down.
    """
    if not (len(stage_delta_vs_m_s) == len(isp_s) == len(epsilons)):
        raise ValueError("split, isp_s and epsilons must have equal length")
    masses = [0.0] * len(isp_s)
    mass_above = float(payload_mass_kg)
    for i in range(len(isp_s) - 1, -1, -1):  # top stage first
        masses[i] = stage_own_mass_kg(
            stage_delta_vs_m_s[i], isp_s[i], epsilons[i], mass_above
        )
        mass_above += masses[i]
    return mass_above, tuple(masses)


def optimize_staging(
    total_delta_v_m_s: float,
    payload_mass_kg: float,
    isp_s: list[float],
    epsilons: list[float],
) -> OptimizedStaging:
    """Grid-search the delta-v split minimising gross mass (2-3 stages).

    A coarse grid over split fractions is followed by successive local
    refinement rounds around the best point found.  Infeasible splits
    (a stage asked for more delta-v than its epsilon allows) are skipped.
    """
    _validate_optimizer_inputs(total_delta_v_m_s, payload_mass_kg, isp_s, epsilons)
    n = len(isp_s)
    total = float(total_delta_v_m_s)

    def evaluate(fractions: tuple[float, ...]) -> float | None:
        if any(f <= 0.0 for f in fractions):
            return None
        split = [f * total for f in fractions]
        try:
            gross, _ = gross_mass_for_split(split, payload_mass_kg, isp_s, epsilons)
        except ValueError:
            return None
        return gross

    # Coarse grid over the split fractions (they must sum to 1).
    best_fractions: tuple[float, ...] | None = None
    best_gross = math.inf
    steps = 50
    if n == 2:
        candidates = [
            (i / steps, 1.0 - i / steps) for i in range(1, steps)
        ]
    else:
        candidates = [
            (i / steps, j / steps, 1.0 - i / steps - j / steps)
            for i in range(1, steps)
            for j in range(1, steps - i)
        ]
    for fractions in candidates:
        gross = evaluate(fractions)
        if gross is not None and gross < best_gross:
            best_gross, best_fractions = gross, fractions
    if best_fractions is None:
        raise ValueError(
            "no feasible staging split: total delta-v too high for the "
            "given Isp / epsilon values"
        )

    # Local refinement: shrink a search window around the incumbent.
    window = 2.0 / steps
    for _ in range(60):
        improved = False
        # Move a little delta-v share from stage j to stage i.
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for scale in (1.0, 0.5, 0.25):
                    trial = list(best_fractions)
                    shift = window * scale
                    if trial[j] - shift <= 0.0:
                        continue
                    trial[i] += shift
                    trial[j] -= shift
                    gross = evaluate(tuple(trial))
                    if gross is not None and gross < best_gross - 1e-9:
                        best_gross, best_fractions = gross, tuple(trial)
                        improved = True
        if not improved:
            window *= 0.5
            if window < 1e-7:
                break

    split = tuple(f * total for f in best_fractions)
    gross, masses = gross_mass_for_split(split, payload_mass_kg, isp_s, epsilons)
    equal_split = [total / n] * n
    try:
        equal_gross, _ = gross_mass_for_split(
            equal_split, payload_mass_kg, isp_s, epsilons
        )
    except ValueError:
        equal_gross = math.inf
    return OptimizedStaging(
        total_delta_v_m_s=total,
        payload_mass_kg=float(payload_mass_kg),
        stage_delta_vs_m_s=split,
        stage_masses_kg=masses,
        gross_mass_kg=gross,
        equal_split_gross_mass_kg=equal_gross,
    )
