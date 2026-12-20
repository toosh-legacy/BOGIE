export type Mode =
  | 'SUCCESS'
  | 'ENERGY_DEATH'
  | 'SLOPE_STALL'
  | 'ROCK_BLOCK'
  | 'TIP_OVER'
  | 'COLD_SOAK'
  | 'TIMEOUT'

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
  kind: 'reconstruction' | 'synthetic'
  design: DesignJSON
  parts: Record<string, PartRef>
  mass_kg: number
  result: ResultSummary
  soc_trace: [number, number, number][]
  side_svg: string
  top_svg: string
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
  rocks: [number, number][]
  stops_m: number[]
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
  predicted_mode: string | null
  true: number
  mode: Mode
  progress: number
  fail_x_m: number | null
  distance_slots: number
  side_svg: string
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

export interface Headline {
  file: string
  summary: Record<string, number | string | boolean>
  run_a?: RunBlock
  run_b?: RunBlock
}

export interface AppData {
  gallery: Gallery
  terrain: Terrain
  mission: Mission
  catalog: Catalog
  runs: Headline[]
}
