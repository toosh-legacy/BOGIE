export type Mode =
  | 'SUCCESS'
  | 'ENERGY_DEATH'
  | 'SLOPE_STALL'
  | 'ROCK_BLOCK'
  | 'TIP_OVER'
  | 'COLD_SOAK'
  | 'TIMEOUT'
  | 'WHEEL_FAILURE'
  | 'OVERHEAT'
  | 'RADIATION_DOSE'
  | 'COMMS_LOSS'
  | 'MOTOR_FAILURE'

export interface ResultSummary {
  design_hash: string
  mode: Mode
  progress: number
  fail_x_m: number | null
  time_h: number
  time_sols: number
  drive_hours: number
  energy_margin: number
  stability_margin_deg: number
  thermal_margin_w: number
  stops_reached: number
  score: number
  solar_in_wh: number
  load_wh: number
}

export interface PartRef {
  id: string
  name: string
  mass_kg: number
  estimated: boolean
  synthetic: boolean
}

export interface DesignJSON {
  parts: Record<string, string>
  array_tilt_deg: number
  drive_speed_frac: number
}

export interface GalleryEntry {
  hash: string
  label: string
  kind: 'reconstruction' | 'synthetic' | 'generated'
  design: DesignJSON
  parts: Record<string, PartRef>
  mass_kg: number
  result: ResultSummary
  soc_trace: [number, number, number][]
  side_svg: string
  top_svg: string
  geometry: Geometry
}

/** rover_sim.geometry.RoverGeometry (x forward, y left, z up, metres). */
export interface Geometry {
  design_hash: string
  wheel_count: number
  wheel_diameter_m: number
  wheel_width_m: number
  wheelbase_m: number
  track_width_m: number
  clearance_m: number
  suspension_kind: string
  body_length_m: number
  body_width_m: number
  body_height_m: number
  wheel_x: number[]
  mast_x: number
  mast_height_m: number
  camera_on_body: boolean
  power_kind: 'solar' | 'rtg' | string
  array_length_m: number
  array_width_m: number
  array_tilt_deg: number
  rtg_scale: number
  arm_reach_m: number
  shoulder_x: number
  shoulder_z: number
  comms_xy: [number, number]
  total_mass_kg: number
  com: [number, number, number]
  rtg_dims_m: [number, number]
  rtg_center: [number, number]
  deck_z: number
}

export interface Gallery {
  catalog_version: string
  mission: string
  terrain_seed: number
  entries: GalleryEntry[]
}

export interface Terrain {
  seed: number
  segment_m: number
  x_m: number[]
  elevation_m: number[]
  slope_deg: number[]
  rock_field: boolean[]
  /** Rocks for the 3D drive: [along-track m, lateral m (+ left), diameter m, height m], largest first-N. */
  rocks3d?: { total: number; shown: number; min_height_m: number; band_m: number; rocks: [number, number, number, number][] } | null
  stops_m: number[]
  soft?: boolean[]
}

export interface Mission {
  id: string
  name: string
  body: string
  distance_m: number
  sol_length_h: number
  daylight_hours: number
  max_sols: number
  gravity_mps2: number
  terrain_seed: number
  science_stops: number
  drive_model?: 'empirical' | 'terramechanics'
  environment_preset?: string
  soil?: string
  soft_soil?: string
  soft_patch_fraction?: number
  terrain_kind?: string
  mass_cap_kg?: number
  environment?: Environment | null
  /** Real-route provenance (catalog/routes) when terrain comes from a DTM profile. */
  route?: { id: string; dtm?: string; dtm_dataset?: string; credit?: string } | null
}

/** Per-sol weather and ageing (rover_sim.environment), null when benign. */
export interface Environment {
  preset: string
  tau: number[]
  solar_transmission_factor: number[]
  dust_factor: number[]
  storm: boolean[]
  rtg_factor: number[]
}

export interface MissionIndexRow {
  id: string
  name: string
  body: string
  distance_m: number
  drive_model: string
  environment_preset: string
  soil: string
  designs: number
  modes: Partial<Record<Mode, number>>
  real_route?: boolean
  generated?: number
}

export interface GeneratorStatus {
  status: 'ok' | 'incompatible' | 'missing'
  model?: string
  model_catalog?: string
  catalog: string
}

export interface MissionBundle {
  mission: Mission
  terrain: Terrain
  gallery: Gallery
}

export interface CatalogPart {
  id: string
  name: string
  source_rover: string
  mass_kg: number
  specs: Record<string, number | string | boolean>
  estimated: boolean
  synthetic: boolean
  source: string
  notes: string
}

export interface Catalog {
  version: string
  slots: Record<string, CatalogPart[]>
}

export interface RunWinner {
  hash: string
  predicted: number
  predicted_std: number
  true: number
  mode: Mode
  progress: number
  fail_x_m: number | null
  distance_slots: number
}

export interface SurrogateReport {
  n: number
  mae: number
  rmse: number
  baseline_mae: number
  coverage_2sigma: number
  mean_std: number
  mode_accuracy: number
  mode_majority_rate: number
}

export interface RunRound {
  round: number
  validated: number
  mae_on_validated: number
  mean_gap_on_validated: number
  validated_true_mean: number
  validated_success_rate: number
  best_true_so_far: number
}

export interface RunBlock {
  name: string
  winners: RunWinner[]
  sim_budget: number
  model_version: string
  surrogate_report: SurrogateReport
  rounds: RunRound[]
}

export interface CompareSummary {
  a_true_mean: number
  b_true_mean: number
  a_pred_mean: number
  b_pred_mean: number
  a_gap: number
  b_gap: number
  a_success_rate: number
  b_success_rate: number
  a_best_true: number
  b_best_true: number
  b_beats_a: boolean
  budget_each: number
}

export interface Experiment {
  budget: string
  seed: number
  summary: CompareSummary
  run_a: RunBlock
  run_b: RunBlock
}

export interface RunsData {
  pooled: Record<string, CompareSummary & { seeds: number[] }>
  experiments: Experiment[]
}

export interface RepairSide {
  hash: string
  mode: Mode
  score: number
  fail_x_m: number | null
}

export interface RepairCase {
  label: string
  before: RepairSide
  after: RepairSide
  diff: { parts: Record<string, [string, string]>; knobs: Record<string, [number, number]> }
  why: string[]
  evidence: string[]
  sim: Record<'before' | 'after', { mode: Mode; progress: number; fail_x_m: number | null; score: number }>
  consistent: boolean
  /** stored record from an older catalog, not re-simulated */
  stale?: boolean
  sims_used: number | null
  side_svg: Record<'before' | 'after', string>
}

export interface RepairsData {
  summary: {
    random_failed: number
    repaired_to_success: number
    rate: number
    by_mode: Record<string, { n: number; fixed: number }>
    mean_sims_used: number
    run: string
  } | null
  cases: RepairCase[]
}

export interface AppData {
  /** mars_rocky_v1 terrain/mission, used by the repairs view */
  terrain: Terrain
  mission: Mission
  missions: { seed: number; generator?: GeneratorStatus; missions: MissionIndexRow[] }
  catalog: Catalog
  runs: RunsData
  repairs: RepairsData
  results: Results | null
}

type CI = [number, number]
type MS = [number, number] | null

export interface Results {
  full_run: { source: string; ci: string; rows: { mission: string; sims: number; n: number; a_gap: CI; b_gap: CI; a_true_mean: CI; b_true_mean: CI; true_diff_b_minus_a: CI; b_better_calibrated: number; b_higher_true: number }[] } | null
  gnn_vs_mlp: { source: string; n_train: number; missions: Record<string, Record<'unseen_parts' | 'random_split', Record<'mlp' | 'gnn', { mae: number; baseline_mae: number; mode_accuracy: number; coverage_2sigma: number; n_test: number }>>> } | null
  corpus_value: { source: string; train_rows_full: number; test: { uniform: number; boundary: number }; arms: Record<string, Record<string, { n_train: number; uniform: { mae: number; success_auc: number; mode_acc: number }; boundary: { mae: number; success_auc: number; mode_acc: number } }>> } | null
  calibration: { source: string; target: number; n_calib: number; pooled: Record<string, CI>; held_out: Record<string, Record<string, CI>>; modes: Record<string, number> } | null
  generative: { source: string; budget: number; reps: number; holdout: string; model: string; summary: Record<string, Record<string, Record<string, MS>>>; upgrades: { holdout: string[]; reps: number | null; summary: Record<string, Record<string, Record<string, MS>>> } } | null
  multifidelity: { source: string; missions: string[]; seeds: number[]; gif: string | null; summary: Record<string, number | Record<string, number>>; runs: { mission: string; seed: number; baseline_fail_in_mujoco: number; verify_drives: number; verify_s: number; screen_s: number; baseline_pass: number; mf_pass: number }[] } | null
  bench: { source: string[]; physics?: { n_designs: number; n_segments: number; backend: string; missions: Record<string, { numpy_s: number; jax_s: number; speedup: number; max_rel_err_power: number; drive_model: string }> }; surrogate_cpu?: Record<string, number>; gpu?: { device: string; rows: number; predict_rows: number; results: { model: string; device: string; fit_s: number; predict_s: number }[] } } | null
}
