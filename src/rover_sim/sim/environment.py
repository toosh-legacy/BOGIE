"""Seeded, vectorized per-sol environment and degradation time series.

Independent of the simulator: ``generate_environment`` turns an
:class:`EnvironmentConfig` into arrays (one entry per sol) of multiplicative
factors and temperature offsets that the energy/thermal model can apply on top
of a :class:`~rover_sim.catalog.mission.Mission`'s static values. Every default is
neutral, so ``EnvironmentConfig()`` (the ``"benign"`` preset) yields factors of
exactly 1.0, zero temperature deltas and no storms: existing missions are
unchanged.

Model summary
-------------
* Solar longitude advances linearly, ``Ls = ls_start + 360 * sol / 668.6``.
* Optical depth ``tau = tau_base + tau_season_amp * cos(Ls - 250 deg)``
  (dust season peaks near perihelion, Ls ~250), raised during storms.
* Storms: Poisson starts with rate ``dust_storm_rate_per_sol * (1 + cos(Ls-250))``
  (seasonal modulation with the same mean), exponential durations; a storm
  ramps up over its first 15 %, plateaus at ``storm_tau_peak`` and eases back
  over its last 25 %. ``forced_storm_start_sol`` injects a deterministic one.
* Transmission (relative to the mission's baseline ``atmos_transmission``,
  which is taken to correspond to ``tau_base``)::

      T = exp(-k * (tau - tau_base) / cos(zenith_eff))

  ``k = forward_scatter_k`` (default 0.3) is an effective-extinction factor:
  pure Beer-Lambert (k = 1) gives the *direct* beam only and badly
  over-predicts losses, because Martian dust scatters strongly forward and a
  flat array still collects much of the diffuse sky. With k = 0.3 and
  zenith_eff = 30 deg, a jump from tau 0.5 to 8 gives T ~ 0.07, consistent in
  order with Opportunity's ~22 Wh/sol at tau ~10.8 (June 2018) versus a few
  hundred Wh/sol beforehand. Benign: tau == tau_base, so T == 1 exactly.
* Array dust factor: multiplicative deposition ``d *= (1 - dep)`` (boosted by
  ``storm_deposition_mult`` during storms) and Poisson cleaning events that
  recover ``cleaning_recovery_frac`` of the lost fraction; clipped to [0.05, 1].
* RTG: ``0.5**(t/half_life) * (1 - thermocouple_loss)**t`` with t in years
  since fuelling (``rtg_age_years_at_start + mission_start_years + elapsed``).
* Battery, wheels, motor: linear wear helpers clipped to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

PU238_HALF_LIFE_YEARS = 87.7
MARS_YEAR_SOLS = 668.6
MARS_SOL_DAYS = 1.02749
DUST_FLOOR = 0.05
_PERIHELION_LS_DEG = 250.0

SOURCES: dict[str, str] = {
    "tau": (
        "Lemmon, M. T. et al. (2015), 'Dust aerosol, clouds, and the atmospheric optical "
        "depth record over 5 Mars years of the Mars Exploration Rover mission', Icarus 251:96-111: "
        "typical clear-season tau ~0.3-0.9, dust season (Ls 180-360) higher; regional storms "
        "tau ~2-3."
    ),
    "global_storm_2018": (
        "NASA/JPL Opportunity mission updates, June 2018 (PIA22521 et al.): planet-encircling "
        "dust storm first detected by MRO 30 May 2018 (Ls ~185); tau reached ~10.8 on sol 5111 "
        "(10 Jun 2018), array output fell from >650 Wh/sol in early May to ~22 Wh/sol and contact "
        "was lost (PIA22521, https://www.jpl.nasa.gov/images/pia22521-shades-of-martian-darkness/); "
        "Guzewich, S. D. et al. (2019), GRL 46:71-79 (doi:10.1029/2018GL080839; tau peaked 8.5 at Gale), 'Mars Science Laboratory observations of the 2018/Mars Year 34 global dust "
        "storm': diurnal temperature range strongly reduced (lower maxima, higher minima)."
    ),
    "dust_deposition": (
        "Stella, P. M. & Herman, J. A. (2010), 'The Mars Surface Environment and Solar Array "
        "Performance', IEEE PVSC (MER ~0.14-0.28 %/sol array dust losses) [not independently located]; Lorenz, R. D. et "
        "al. (2021), 'Lander and rover histories of dust accumulation on and removal from "
        "solar arrays on Mars', Planet. Space Sci. 207:105337 (typical ~0.2 %/sol, range 0.05-2 %/sol; "
        "MER cleaning events); Vicente-Retortillo, A. et al. (2018), 'Seasonal deposition and lifting of "
        "dust on Mars as observed by the Curiosity rover', Sci. Rep. 8:17576."
    ),
    "rtg": (
        "Pu-238 half-life 87.7 yr. MMRTG power decline ~4.8 %/yr combined (fuel decay ~0.8 %/yr "
        "plus thermoelectric degradation ~4 %/yr), a JPL planning rate for the MSL MMRTG on a hot Mars "
        "(NASA New Frontiers 4 MMRTG briefing, https://newfrontiers.larc.nasa.gov/NF4/PDF_FILES/02-Zakrajsek.pdf); "
        "Woerner, D. (2016), 'A Progress Report on the eMMRTG', J. Electronic Materials 45:1278-1283; "
        "Curiosity MMRTG ~114 W at landing (Lakdawalla 2018)."
    ),
    "battery": (
        "Ratnakumar, B. V., Smart, M. C. et al., JPL reports on MER Li-ion rover batteries "
        "(NTRS 20060051687: marginal capacity change after ~800 sols on Mars; NTRS 20090022179: "
        "Rover Battery Assembly Unit life testing). Per-cycle fade of order 1e-4 to 3e-4 at shallow "
        "depth of discharge is an engineering estimate consistent with these reports."
    ),
    "wheels": (
        "Arvidson, R. E. et al. (2017), 'Relating geologic units and mobility system kinematics "
        "contributing to Curiosity wheel damage at Gale Crater, Mars', J. Terramechanics 73:73-93; "
        "NASA/JPL (21 Mar 2017) 'Breaks Observed in Rover Wheel Treads' (two grousers broken at "
        "16.0 km odometry; three broken grousers ~ 60 % of wheel life; damage accumulating faster "
        "than expected since 2013)."
    ),
    "motor": (
        "NASA/JPL MER status reports: Spirit right-front drive actuator failed on sol 779 "
        "(13 Mar 2006, ~6.8 km odometry), Opportunity right-front steering actuator stalled on "
        "sol 433 (Apr 2005); "
        "modelled as a small linear per-km torque-capability loss."
    ),
}


class EnvironmentConfig(BaseModel):
    """Environment and degradation knobs. All defaults are neutral ("benign")."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # --- clock -----------------------------------------------------------
    sol_length_days: float = Field(default=MARS_SOL_DAYS, gt=0, description="Earth days per sol (for ageing).")
    # --- weather ---------------------------------------------------------
    tau_base: float = Field(
        default=0.5, ge=0, description="Baseline optical depth (maps to Mission.atmos_transmission)."
    )
    tau_season_amp: float = Field(default=0.0, ge=0, description="Seasonal tau amplitude, peak at Ls 250.")
    ls_start_deg: float = Field(default=0.0, description="Solar longitude at mission start, deg.")
    dust_storm_rate_per_sol: float = Field(default=0.0, ge=0, le=1)
    storm_tau_peak: float = Field(default=2.5, ge=0, description="Regional ~2-3, global ~5-10.")
    storm_duration_sols: float = Field(default=20.0, gt=0, description="Mean storm duration (exponential).")
    forced_storm_start_sol: int | None = Field(default=None, ge=0)
    forced_storm_duration_sols: int = Field(default=40, ge=1)
    forward_scatter_k: float = Field(
        default=0.3, gt=0, le=1, description="Effective extinction factor (diffuse light)."
    )
    zenith_eff_deg: float = Field(default=30.0, ge=0, lt=90)
    # --- dust on arrays --------------------------------------------------
    dust_deposition_per_sol: float = Field(default=0.0, ge=0, lt=1, description="Fractional power loss per sol.")
    storm_deposition_mult: float = Field(default=1.0, ge=0)
    cleaning_event_rate_per_sol: float = Field(default=0.0, ge=0, le=1)
    cleaning_recovery_frac: float = Field(default=0.5, ge=0, le=1)
    # --- temperature -----------------------------------------------------
    temp_season_amp_c: float = Field(default=0.0, ge=0, description="Seasonal offset amplitude, warm at Ls 250.")
    diurnal_swing_extra_c: float = Field(default=0.0, ge=0, description="Adds to day, subtracts from night.")
    storm_day_cooling_c: float = Field(default=0.0, ge=0, description="Day max reduction at full storm strength.")
    storm_night_warming_c: float = Field(default=0.0, ge=0, description="Night min increase at full storm strength.")
    # --- degradation -----------------------------------------------------
    rtg_half_life_years: float | None = Field(default=None, gt=0, description="None = no decay; Pu-238 is 87.7.")
    rtg_thermocouple_loss_per_year: float = Field(default=0.0, ge=0, lt=1)
    rtg_age_years_at_start: float = Field(default=0.0, ge=0)
    battery_fade_per_cycle: float = Field(default=0.0, ge=0, lt=1)
    wheel_wear_per_km_rocky: float = Field(default=0.0, ge=0)
    wheel_wear_benign_ratio: float = Field(
        default=0.1, ge=0, le=1, description="Wear on non-rocky km relative to rocky."
    )
    wheel_failure_threshold: float = Field(default=0.0, ge=0, lt=1)
    motor_degradation_per_km: float = Field(default=0.0, ge=0)
    # --- soil ------------------------------------------------------------
    soil_type: str = "mars_regolith_nominal"


@dataclass(frozen=True)
class Environment:
    """Per-sol arrays (length ``sols``) plus wear helpers bound to ``cfg``."""

    cfg: EnvironmentConfig
    ls_deg: np.ndarray
    tau: np.ndarray
    solar_transmission_factor: np.ndarray
    dust_factor: np.ndarray
    storm: np.ndarray
    cleaning_event: np.ndarray
    ambient_day_delta_c: np.ndarray
    ambient_night_delta_c: np.ndarray
    rtg_factor: np.ndarray

    def battery_capacity_factor(self, cycles) -> np.ndarray:
        """Remaining capacity fraction after ``cycles`` charge cycles (linear fade)."""
        return np.clip(1.0 - self.cfg.battery_fade_per_cycle * np.asarray(cycles, float), 0.0, 1.0)

    def wheel_integrity(self, km, rocky_fraction) -> np.ndarray:
        """Wheel integrity in [0, 1] after ``km`` driven, ``rocky_fraction`` of it over sharp rock."""
        c = self.cfg
        r = np.clip(np.asarray(rocky_fraction, float), 0.0, 1.0)
        rate = c.wheel_wear_per_km_rocky * (r + c.wheel_wear_benign_ratio * (1.0 - r))
        return np.clip(1.0 - rate * np.asarray(km, float), 0.0, 1.0)

    def wheel_failed(self, km, rocky_fraction) -> np.ndarray:
        """True where wheel integrity has dropped to the failure threshold (never if it is 0)."""
        return (
            self.wheel_integrity(km, rocky_fraction) <= self.cfg.wheel_failure_threshold
            if self.cfg.wheel_failure_threshold > 0
            else np.zeros(np.shape(km), bool)
        )

    def motor_factor(self, km) -> np.ndarray:
        """Drive-motor torque capability fraction after ``km`` driven."""
        return np.clip(1.0 - self.cfg.motor_degradation_per_km * np.asarray(km, float), 0.0, 1.0)


def _season(ls_deg: np.ndarray) -> np.ndarray:
    return np.cos(np.radians(ls_deg - _PERIHELION_LS_DEG))


def _storm_shape(n: int) -> np.ndarray:
    """Strength profile in (0, 1] for a storm lasting n sols."""
    x = (np.arange(n) + 0.5) / n
    return np.clip(np.minimum(x / 0.15, (1.0 - x) / 0.25), 0.0, 1.0)


def generate_environment(cfg: EnvironmentConfig, sols: int, seed: int, mission_start_years: float = 0.0) -> Environment:
    """Generate per-sol environment arrays. Deterministic for a given (cfg, sols, seed)."""
    if sols < 1:
        raise ValueError("sols must be >= 1")
    rng = np.random.default_rng(seed)
    # Draw all random streams unconditionally so presets differ only by config.
    u_storm = rng.random(sols)
    u_dur = rng.random(sols)
    u_clean = rng.random(sols)

    t = np.arange(sols, dtype=float)
    ls = (cfg.ls_start_deg + 360.0 * t / MARS_YEAR_SOLS) % 360.0
    season = _season(ls)

    # --- storms: strength in [0, 1] -----------------------------------
    strength = np.zeros(sols)
    storm = np.zeros(sols, bool)
    rate = cfg.dust_storm_rate_per_sol * (1.0 + season)
    starts = np.flatnonzero(u_storm < rate)
    durs = np.maximum(1, np.round(-cfg.storm_duration_sols * np.log1p(-u_dur[starts]))).astype(int)
    windows = list(zip(starts.tolist(), durs.tolist()))
    if cfg.forced_storm_start_sol is not None and cfg.forced_storm_start_sol < sols:
        windows.append((cfg.forced_storm_start_sol, cfg.forced_storm_duration_sols))
    for s, d in windows:
        e = min(sols, s + d)
        strength[s:e] = np.maximum(strength[s:e], _storm_shape(d)[: e - s])
        storm[s:e] = True

    background = np.maximum(cfg.tau_base + cfg.tau_season_amp * season, 0.0)
    tau = background + strength * np.maximum(cfg.storm_tau_peak - background, 0.0)
    m = cfg.forward_scatter_k / np.cos(np.radians(cfg.zenith_eff_deg))
    trans = np.exp(-m * (tau - cfg.tau_base))

    # --- dust on arrays (sequential recurrence; cheap) ------------------
    dep = cfg.dust_deposition_per_sol * np.where(storm, cfg.storm_deposition_mult, 1.0)
    keep = np.clip(1.0 - dep, 0.0, 1.0)
    clean = u_clean < cfg.cleaning_event_rate_per_sol
    dust = np.empty(sols)
    d = 1.0
    for i in range(sols):
        if i:
            d *= keep[i]
            if clean[i]:
                d += cfg.cleaning_recovery_frac * (1.0 - d)
            d = min(1.0, max(DUST_FLOOR, d))
        dust[i] = d

    # --- temperature offsets -------------------------------------------
    seasonal_t = cfg.temp_season_amp_c * season
    day = seasonal_t + cfg.diurnal_swing_extra_c - cfg.storm_day_cooling_c * strength
    night = seasonal_t - cfg.diurnal_swing_extra_c + cfg.storm_night_warming_c * strength

    # --- RTG ------------------------------------------------------------
    years = cfg.rtg_age_years_at_start + mission_start_years + t * cfg.sol_length_days / 365.25
    rtg = np.ones(sols)
    if cfg.rtg_half_life_years is not None:
        rtg = rtg * 0.5 ** (years / cfg.rtg_half_life_years)
    if cfg.rtg_thermocouple_loss_per_year > 0:
        rtg = rtg * (1.0 - cfg.rtg_thermocouple_loss_per_year) ** years

    return Environment(
        cfg=cfg,
        ls_deg=ls,
        tau=tau,
        solar_transmission_factor=trans,
        dust_factor=dust,
        storm=storm,
        cleaning_event=clean,
        ambient_day_delta_c=day,
        ambient_night_delta_c=night,
        rtg_factor=rtg,
    )


_MARS_DEGRADATION = dict(
    rtg_half_life_years=PU238_HALF_LIFE_YEARS,
    rtg_thermocouple_loss_per_year=0.040,  # + ~0.8 %/yr decay = ~4.8 %/yr MMRTG total
    battery_fade_per_cycle=0.0002,
    wheel_wear_per_km_rocky=0.03,  # ~50 % integrity after ~16 km mostly-rocky (MSL 2017)
    wheel_failure_threshold=0.4,
    motor_degradation_per_km=0.005,
)
_MARS_NOMINAL = dict(
    tau_base=0.5,
    tau_season_amp=0.2,
    ls_start_deg=90.0,
    dust_deposition_per_sol=0.0022,
    cleaning_event_rate_per_sol=0.005,
    cleaning_recovery_frac=0.3,
    temp_season_amp_c=8.0,
    **_MARS_DEGRADATION,
)

ENV_PRESETS: dict[str, EnvironmentConfig] = {
    "benign": EnvironmentConfig(),
    "mars_nominal": EnvironmentConfig(**_MARS_NOMINAL),
    "mars_dust_season": EnvironmentConfig(
        **{
            **_MARS_NOMINAL,
            "ls_start_deg": 250.0,
            "tau_season_amp": 0.4,
            "dust_storm_rate_per_sol": 0.03,
            "storm_tau_peak": 2.5,
            "storm_duration_sols": 15.0,
            "storm_deposition_mult": 2.0,
            "storm_day_cooling_c": 8.0,
            "storm_night_warming_c": 5.0,
        }
    ),
    "mars_global_storm": EnvironmentConfig(
        **{
            **_MARS_NOMINAL,
            "ls_start_deg": 185.0,
            "tau_season_amp": 0.1,
            "forced_storm_start_sol": 5,
            "forced_storm_duration_sols": 40,
            "storm_tau_peak": 10.8,  # Opportunity measured tau 10.8 on sol 5111 (10 Jun 2018)
            "storm_deposition_mult": 3.0,
            "storm_day_cooling_c": 20.0,
            "storm_night_warming_c": 10.0,
        }
    ),
    "lunar": EnvironmentConfig(
        sol_length_days=29.53,
        tau_base=0.0,
        diurnal_swing_extra_c=40.0,
        rtg_half_life_years=PU238_HALF_LIFE_YEARS,
        rtg_thermocouple_loss_per_year=0.040,
        battery_fade_per_cycle=0.0002,
        wheel_wear_per_km_rocky=0.02,
        motor_degradation_per_km=0.005,
        soil_type="lunar_regolith",
    ),
    "aging_rtg": EnvironmentConfig(**{**_MARS_NOMINAL, "rtg_age_years_at_start": 10.0}),
}
