/* Mission runs: types and data access.
 *
 * Live: `rover-sim serve` (POST /api/runs, SSE stream, filtered GET /api/runs), results saved to
 * SQLite on the server. Offline: the read-only snapshot in data/runs_snapshot/ written by
 * scripts/web/seed_runs.py, filtered here with the same rules as rover_sim.data.run_store. */
import type { DesignJSON, Geometry, Mode, StudioChange, StudioDrive, StudioPrediction, StudioRoute } from './types'

export type Role = 'start' | 'surrogate' | 'critic'
export interface Suspect { cls: string; label: string; share: number }
export interface MissionInfo { id: string; name: string; body: string; distance_m: number | null; suspects: Suspect[] }

export interface RunSim {
  score: number
  mode: Mode
  robust_success: boolean
  n_success: number
  distance_m: number
  progress: number
  energy_margin: number
  stability_margin_deg: number
  fail_x_m: number | null
  fail_seg: number | null
  fail_seed: number | null
  fail_terrain: string[]
  per_seed: { seed: number; mode: Mode; score: number; distance_m: number }[]
}

/** Full-route playthrough of one design on one terrain seed (rover_sim.search.playthrough). */
export interface PlayEvent { k: 'start' | 'stop' | 'close' | 'fail' | 'finish'; x: number; t: number; label: string; cause?: string }
export interface WhyItem { label: string; value: number | null; limit: number | null; unit: string; text: string; bad: boolean }
export interface PlayFail { mode: Mode; what: string; x_m: number; t_h: number; seg: number; classes: string[]; why: WhyItem[]; parts: { slot: string; id: string; name: string }[]; evidence: string[] }
export interface PlayOut { energy_wh: number | null; solar_wh: number | null; min_soc: number | null; tip_deg: number | null; thermal_w: number | null; sols: number | null; drive_h: number | null; stops: number; n_stops: number }
export interface PlaySeed {
  seed: number
  mode: Mode
  score: number
  distance_m: number
  time_h: number
  /** time (0.01 h), chainage (m), charge (0.1 %), activity per row: "0" wait, "1" drive, "2" science stop */
  t: number[]
  x: number[]
  s: number[]
  a: string
  events: PlayEvent[]
  fail: PlayFail | null
  out: PlayOut | null
}
/** Design-independent strip data for one seed. */
export interface Track {
  seed: number
  length_m: number
  segment_m: number
  x_m: number[]
  elevation_m: number[]
  bands: Record<string, [number, number][]>
  labels: Record<string, string>
  rocks: [number, number][]
  stops: number[]
}

export interface RunEntry {
  role: Role
  source: string
  hash: string
  design: DesignJSON
  part_names: Record<string, string>
  change: StudioChange | null
  /** every change of the proposal (older runs: absent, use `change`) */
  changes?: StudioChange[]
  n_changes?: number
  label: string
  why: string
  pred: StudioPrediction | null
  sim: RunSim
  mass_kg: number
  trace: [number, number, number][]
  won: boolean
  kept: boolean
  geometry: Geometry
  cad_glb?: boolean
  has_drive?: boolean
  /** per terrain seed (runs from before the full playthrough: absent) */
  play?: PlaySeed[]
}

export interface RunIteration { idx: number; entries: RunEntry[]; winner: Role | 'tie' | null; kept: Role | null; current_score?: number }

export interface RunHeader {
  run_id?: string
  mission: { id: string; name: string; body: string; gravity: number }
  seed: number
  seeds: number[]
  max_iter: number
  route: StudioRoute
  suspects: Suspect[]
  surrogate: boolean
  critic: string
  model_notes: string[]
  tracks?: Track[]
  sol_h?: number
}

export interface RunFinal { stop_reason: string | null; stop_label?: string; n_iterations: number; best_score: number | null; best_design_hash: string | null; best_mode: Mode | null }

export interface RunRow {
  id: string
  mission: string
  seed: number
  max_iter: number
  n_seeds: number
  created_at: string
  finished_at: string | null
  status: RunStatus
  n_iterations: number
  stop_reason: string | null
  start_score: number | null
  best_score: number | null
  best_design_hash: string | null
  best_mode: Mode | null
  catalog_version: string
  score_version: string
  error: string | null
}

export interface RunDetail extends RunRow { header: RunHeader | null; iterations: RunIteration[] }

export interface IterRow {
  run_id: string
  idx: number
  role: Role
  won: boolean
  kept: boolean
  source: string
  design_hash: string
  change_slot: string | null
  change_old: string | null
  change_new: string | null
  change_label: string | null
  changes?: StudioChange[]
  n_changes?: number
  pred_mean: number | null
  pred_lo: number | null
  pred_hi: number | null
  p_success: number | null
  sim_mode: Mode
  score: number
  distance_m: number
  robust_success: boolean
  energy_margin: number
  stability_margin_deg: number
  fail_seg: number | null
  fail_x_m: number | null
  fail_terrain: string[]
  design: DesignJSON
  has_drive: boolean
  mission: string
  seed: number
}

export interface WinStats { rounds: number; surrogate: number; critic: number; tie: number; kept: number }
export interface RunList { runs: RunRow[]; iterations: IterRow[]; stats: WinStats }
export interface Filters { mission?: string; suspect?: string; part?: string; used?: 'true' | 'false'; mode?: string; proposer_won?: string; changes?: 'single' | 'multi' }

/** Every change of an entry or log row (older data carries only the first, or none at the start). */
export const changesOf = (e: { change?: StudioChange | null; changes?: StudioChange[] }): StudioChange[] =>
  e.changes ?? (e.change ? [e.change] : [])
const nChanges = (r: IterRow) => r.n_changes ?? (r.changes?.length ?? (r.change_slot ? 1 : 0))

interface Snapshot { generated: string; missions: MissionInfo[]; runs: RunRow[]; iterations: IterRow[] }

export const STOP_TEXT: Record<string, string> = {
  converged: 'Converged: finishes on every seed and neither proposer improved it',
  max_iterations: 'Stopped at the iteration limit',
  no_proposals: 'No untried change left',
}
/** runs.status: searching -> recording (MuJoCo drives) -> done; 'incomplete' when the server
 * stopped mid-run; 'running' in older databases. */
export type RunStatus = 'searching' | 'recording' | 'done' | 'error' | 'incomplete' | 'running'
const STATUS_LABEL: Record<string, string> = {
  searching: 'Searching…',
  running: 'Running…',
  recording: 'Recording drives…',
  incomplete: 'Incomplete (server stopped)',
  error: 'Failed',
}
/** Short status of a saved run for tables: the stop reason once done. */
export const runStatusText = (r: { status: string; stop_reason: string | null }) =>
  r.status === 'done' ? STOP_TEXT[r.stop_reason ?? '']?.split(':')[0] ?? r.stop_reason ?? 'Done' : STATUS_LABEL[r.status] ?? r.status

export const ROLE_LABEL: Record<Role, string> = { start: 'Random start', surrogate: 'Surrogate', critic: 'Critic' }

const DEFAULT_API = 'http://127.0.0.1:8765'
/** The server has no auth and binds loopback only, so the page only ever talks to a loopback URL. */
export const loopbackApi = (raw: string | null | undefined): string | null => {
  if (!raw) return null
  try {
    const u = new URL(raw)
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return null
    if (!['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname)) return null
    return u.origin
  } catch {
    return null
  }
}
/** rover-sim serve URL: ?api= (remembered), then localStorage bogie-api, then VITE_BOGIE_API, then :8765.
 *  `explicit` is false when none was given and the default is used. */
const { url: API_URL, explicit: API_EXPLICIT } = (() => {
  const q = typeof location !== 'undefined' ? loopbackApi(new URLSearchParams(location.search).get('api')) : null
  let stored: string | null = null
  try {
    if (q) localStorage.setItem('bogie-api', q)
    stored = loopbackApi(localStorage.getItem('bogie-api'))
  } catch {
    /* storage blocked */
  }
  const given = q ?? stored ?? loopbackApi(import.meta.env.VITE_BOGIE_API)
  return { url: given ?? DEFAULT_API, explicit: given !== null }
})()
export const API = API_URL
/** A hosted copy (e.g. GitHub Pages) never probes the visitor's loopback unless asked to with ?api=:
 *  the request would only fail, log a console error, or trigger a local-network permission prompt. */
const PAGE_IS_LOCAL = typeof location === 'undefined' || ['', '127.0.0.1', 'localhost', '[::1]'].includes(location.hostname)
const SNAP = './data/runs_snapshot'

const cache = new Map<string, Promise<unknown>>()
export function getJSON<T>(url: string, keep = true): Promise<T> {
  let p = keep ? cache.get(url) : undefined
  if (!p) {
    p = fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
      return r.json()
    })
    p.catch(() => cache.delete(url))
    if (keep) cache.set(url, p)
  }
  return p as Promise<T>
}

let probe: Promise<boolean> | null = null
/** Is `rover-sim serve` running? 0.9 s timeout so the page never waits on it. */
export function serverUp(force = false): Promise<boolean> {
  if (probe && !force) return probe
  if (!PAGE_IS_LOCAL && !API_EXPLICIT) return (probe = Promise.resolve(false))
  probe = (async () => {
    const ac = new AbortController()
    const t = setTimeout(() => ac.abort(), 900)
    try {
      const r = await fetch(`${API}/api/health`, { signal: ac.signal })
      return r.ok
    } catch {
      return false
    } finally {
      clearTimeout(t)
    }
  })()
  return probe
}

const snapshot = () => getJSON<Snapshot>(`${SNAP}/index.json`)

export async function getMissions(live: boolean): Promise<MissionInfo[]> {
  if (live) {
    try {
      return (await getJSON<{ missions: MissionInfo[] }>(`${API}/api/missions`)).missions
    } catch {
      /* fall through to the snapshot */
    }
  }
  return (await snapshot()).missions
}

/** Same rules as RunStore._where. */
export function matches(r: IterRow, f: Filters, tieRounds?: Set<string>): boolean {
  if (f.mission && r.mission !== f.mission) return false
  if (f.suspect && !r.fail_terrain.includes(f.suspect)) return false
  if (f.mode && r.sim_mode !== f.mode) return false
  if (f.proposer_won) {
    if (f.proposer_won === 'tie') {
      if (r.idx === 0 || !tieRounds?.has(`${r.run_id}:${r.idx}`)) return false
    } else if (r.role !== f.proposer_won || !r.won) return false
  }
  if (f.changes === 'single' && nChanges(r) !== 1) return false
  if (f.changes === 'multi' && nChanges(r) < 2) return false
  if (f.part) {
    const used = Object.values(r.design.parts).includes(f.part)
    if (used !== (f.used !== 'false')) return false
  }
  return true
}

export function winStats(rows: IterRow[]): WinStats {
  const its = rows.filter((r) => r.idx > 0)
  const rounds = new Set(its.map((r) => `${r.run_id}:${r.idx}`)).size
  const surrogate = its.filter((r) => r.won && r.role === 'surrogate').length
  const critic = its.filter((r) => r.won && r.role === 'critic').length
  return { rounds, surrogate, critic, tie: rounds - surrogate - critic, kept: its.filter((r) => r.kept).length }
}

export async function listRuns(f: Filters, live: boolean): Promise<RunList> {
  if (live) {
    const q = new URLSearchParams(Object.entries(f).filter(([, v]) => v) as [string, string][])
    try {
      return await getJSON<RunList>(`${API}/api/runs?${q}`, false)
    } catch {
      /* fall through */
    }
  }
  const s = await snapshot()
  const won = new Set(s.iterations.filter((r) => r.won).map((r) => `${r.run_id}:${r.idx}`))
  const ties = new Set(s.iterations.filter((r) => r.idx > 0 && !won.has(`${r.run_id}:${r.idx}`)).map((r) => `${r.run_id}:${r.idx}`))
  const iterations = s.iterations.filter((r) => matches(r, f, ties))
  const iterFilter = f.suspect || f.part || f.mode || f.proposer_won || f.changes
  const ids = new Set(iterations.map((r) => r.run_id))
  const runs = s.runs.filter((r) => (!f.mission || r.mission === f.mission) && (!iterFilter || ids.has(r.id)))
  return { runs, iterations, stats: winStats(iterations) }
}

export async function getRun(id: string, live: boolean): Promise<RunDetail> {
  if (live) {
    try {
      return await getJSON<RunDetail>(`${API}/api/runs/${encodeURIComponent(id)}`, false)
    } catch {
      /* not on the server: try the snapshot */
    }
  }
  return getJSON<RunDetail>(`${SNAP}/runs/${encodeURIComponent(id)}.json`)
}

export async function getDrive(id: string, idx: number, role: Role, live: boolean): Promise<StudioDrive> {
  if (live) {
    try {
      return await getJSON<StudioDrive>(`${API}/api/runs/${encodeURIComponent(id)}/drive/${idx}/${role}`)
    } catch {
      /* fall through */
    }
  }
  return getJSON<StudioDrive>(`${SNAP}/drives/${encodeURIComponent(id)}/${idx}-${role}.json`)
}

export interface Schematic { hash: string; side: string; top?: string }
/** Side (and for kept designs plan) schematic of a design: server renders it, the snapshot has one file per design. */
export async function getSchematic(id: string | null, idx: number, role: Role, hash: string, live: boolean): Promise<Schematic> {
  if (live && id) {
    try {
      return await getJSON<Schematic>(`${API}/api/runs/${encodeURIComponent(id)}/schematic/${idx}/${role}`)
    } catch {
      /* fall through */
    }
  }
  return getJSON<Schematic>(`${SNAP}/schematics/${encodeURIComponent(hash)}.json`)
}

/** The run a mission opens on: converged first, then the highest best score, then fewer iterations. */
export function bestRun(runs: RunRow[]): RunRow | null {
  const done = runs.filter((r) => r.status === 'done' && r.best_score !== null)
  done.sort((a, b) =>
    Number(b.stop_reason === 'converged') - Number(a.stop_reason === 'converged') ||
    (b.best_score ?? 0) - (a.best_score ?? 0) ||
    a.n_iterations - b.n_iterations)
  return done[0] ?? null
}

/** text/plain avoids a CORS preflight. */
export const ITER_CHOICES = [3, 5, 10] as const
/** Start a run on the server (max_iter is capped at 10 there too); resolves to its id. */
export async function startRun(mission: string, seed?: number, maxIter = 10): Promise<string> {
  const r = await fetch(`${API}/api/runs`, {
    method: 'POST',
    headers: { 'Content-Type': 'text/plain' },
    body: JSON.stringify({ mission, seed, max_iter: Math.max(1, Math.min(maxIter, 10)) }),
  })
  const j = await r.json()
  if (!r.ok) throw new Error(j.error ?? `HTTP ${r.status}`)
  return j.id as string
}

export interface StreamHandlers {
  header: (h: RunHeader) => void
  iteration: (it: RunIteration) => void
  summary: (f: RunFinal) => void
  drive: (d: { idx: number; role: Role; drive: StudioDrive }) => void
  done: (f: RunFinal) => void
  error: (msg: string) => void
}

/** Follow a run's SSE stream; returns a function that closes it. */
export function streamRun(id: string, h: StreamHandlers): () => void {
  const es = new EventSource(`${API}/api/runs/${encodeURIComponent(id)}/stream`)
  const on = <T,>(name: string, f: (x: T) => void) => es.addEventListener(name, (e) => f(JSON.parse((e as MessageEvent).data)))
  on('header', h.header)
  on('iteration', h.iteration)
  on('summary', h.summary)
  on('drive', h.drive)
  on<RunFinal>('done', (f) => { h.done(f); es.close() })
  es.addEventListener('error', (e) => {
    const data = (e as MessageEvent).data
    h.error(data ? JSON.parse(data).error : 'Lost the connection to rover-sim serve.')
    es.close()
  })
  return () => es.close()
}
