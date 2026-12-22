/* One playback clock over a design's whole traverse.
 *
 * The fast simulator's trace (time, chainage, charge, activity) plays time-compressed: drive and
 * science-stop time at full weight, each wait (night, low battery, blackout) capped at WAIT_CAP_H,
 * so a 30-sol traverse and a 5-hour one both play in about BASE_S seconds at 1x. Where the route
 * crosses the MuJoCo window (seed of the recorded drive only), the clock switches to the drive's own
 * time: the 3D rover moves, the strip marker follows its x, and the fast-sim time and charge advance
 * by chainage. After the window the fast-sim clock resumes. Playback seconds are "1x seconds";
 * the player multiplies by its speed. */
import type { RunEntry, PlaySeed, RunHeader, Track } from './runs'
import type { StudioDrive } from './types'

export const BASE_S = 240 // 1x seconds for a reference traverse
const WAIT_CAP_H = 0.5
export const SPEEDS = [1, 2, 4, 8, 16, 32, 64]

export interface Trace { T: number[]; X: number[]; S: number[]; A: number[] }
export const decode = (p: PlaySeed): Trace => ({
  T: p.t.map((v) => v / 100),
  X: p.x,
  S: p.s.map((v) => v / 1000),
  A: Array.from(p.a, (c) => Number(c)),
})

/** Effective (compressed) hours of each trace interval; [0] = 0. */
const weights = (tr: Trace) => tr.T.map((t, k) => (k === 0 ? 0 : tr.A[k] === 0 ? Math.min(t - tr.T[k - 1], WAIT_CAP_H) : t - tr.T[k - 1]))
export const effHours = (p: PlaySeed) => weights(decode(p)).reduce((a, b) => a + b, 0)

export interface Window { w0: number; w1: number; dur: number; xs: number[]; ts: number[] }
export const driveWindow = (drive: StudioDrive, header: RunHeader): Window => ({
  w0: header.route.window.start_m,
  w1: header.route.window.start_m + header.route.window.length_m,
  dur: drive.t[drive.t.length - 1] || 1,
  ts: drive.t,
  xs: drive.pose.map((p) => p[0]),
})

export interface PlayState {
  /** mission hours after the start */
  t: number
  /** strip chainage (m): the fast-sim rover, or the MuJoCo rover inside the window */
  x: number
  soc: number
  act: number
  /** m/s, null while waiting */
  v: number | null
  phase: 'fast' | 'mujoco'
  /** drive seconds into the MuJoCo replay (clamped to [0, dur]) */
  driveT: number
}

const lerp = (a: number, b: number, f: number) => a + (b - a) * f
/** index k >= 1 with arr[k-1] <= v <= arr[k] (arr ascending), and the fraction. */
function seek(arr: number[], v: number): [number, number] {
  const n = arr.length
  if (n < 2) return [Math.max(n - 1, 0), 1]
  if (v <= arr[0]) return [1, 0]
  if (v >= arr[n - 1]) return [n - 1, 1]
  let lo = 0, hi = n - 1
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] <= v) lo = m; else hi = m }
  return [hi, (v - arr[lo]) / (arr[hi] - arr[lo] || 1)]
}

export class Timeline {
  readonly tr: Trace
  readonly P: number[] // fast playback seconds at each trace row
  readonly total: number
  readonly win: Window | null
  /** window block: starts at pw0 (playback s), lasts dur; fast time skipped inside it: tw0..tw1 */
  private pw0 = 0
  private skip = 0
  private tw0 = 0
  private tw1 = 0
  private xEnd = 0
  /** the rover reached the MuJoCo window in the fast sim */
  readonly reachesWindow: boolean

  constructor(p: PlaySeed, refEff: number, win: Window | null) {
    this.tr = decode(p)
    const w = weights(this.tr)
    const eff = w.reduce((a, b) => a + b, 0)
    const fastDur = BASE_S * Math.min(Math.max(eff / Math.max(refEff, 1e-6), 0.12), 1.5)
    const rate = eff > 0 ? fastDur / eff : 0
    let acc = 0
    this.P = w.map((v) => (acc += v * rate))
    const xf = this.tr.X[this.tr.X.length - 1] ?? 0
    this.reachesWindow = !!win && xf >= win.w0
    this.win = win
    if (win && this.reachesWindow) {
      this.xEnd = Math.min(win.w1, xf)
      this.tw0 = this.tAtX(win.w0)
      this.tw1 = this.tAtX(this.xEnd)
      this.pw0 = this.pAtT(this.tw0)
      this.skip = this.pAtT(this.tw1) - this.pw0
      this.total = acc - this.skip + win.dur
    } else {
      this.total = acc
    }
  }

  /** first mission time the fast-sim rover reaches chainage x */
  tAtX(x: number): number {
    const { X, T } = this.tr
    const k = X.findIndex((v) => v >= x - 1e-6)
    if (k <= 0) return k === 0 ? T[0] : T[T.length - 1]
    const f = (x - X[k - 1]) / (X[k] - X[k - 1] || 1)
    return lerp(T[k - 1], T[k], f)
  }

  private pAtT(t: number): number {
    const [k, f] = seek(this.tr.T, t)
    return lerp(this.P[k - 1] ?? 0, this.P[k] ?? 0, f)
  }

  private fast(ps: number): Omit<PlayState, 'phase' | 'driveT'> {
    const { T, X, S, A } = this.tr
    if (T.length < 2) return { t: T[0] ?? 0, x: X[0] ?? 0, soc: S[0] ?? 1, act: 0, v: null }
    const [k, f] = seek(this.P, ps)
    const dt = T[k] - T[k - 1]
    const act = A[k]
    return {
      t: lerp(T[k - 1], T[k], f),
      x: lerp(X[k - 1], X[k], f),
      soc: lerp(S[k - 1], S[k], f),
      act,
      v: act === 1 && dt > 0 ? (X[k] - X[k - 1]) / (dt * 3600) : null,
    }
  }

  /** state at playback second p */
  at(p: number): PlayState {
    p = Math.max(0, Math.min(this.total, p))
    const win = this.win
    if (!win || !this.reachesWindow || p < this.pw0) return { ...this.fast(p), phase: 'fast', driveT: 0 }
    if (p < this.pw0 + win.dur) {
      const dT = Math.min(p - this.pw0, win.dur)
      const [k, f] = seek(win.ts, dT)
      const xl = lerp(win.xs[k - 1] ?? 0, win.xs[k] ?? 0, f)
      const x = win.w0 + Math.max(xl, 0)
      const xf = Math.min(x, this.xEnd)
      const tf = this.tAtX(xf)
      const s = this.fast(this.pAtT(tf))
      const j = Math.min(k, win.ts.length - 1)
      const dtf = (win.ts[j] - win.ts[Math.max(j - 1, 0)]) || 1
      const v = (win.xs[j] - win.xs[Math.max(j - 1, 0)]) / dtf
      return { t: tf, x, soc: s.soc, act: 1, v, phase: 'mujoco', driveT: dT }
    }
    return { ...this.fast(p - win.dur + this.skip), phase: 'fast', driveT: win.dur }
  }

  /** playback second at which the fast-sim rover is at mission time t */
  pAt(t: number): number {
    const win = this.win
    if (!win || !this.reachesWindow || t <= this.tw0) return Math.min(this.pAtT(t), this.total)
    if (t < this.tw1) return this.pw0 + (win.dur * (t - this.tw0)) / (this.tw1 - this.tw0 || 1)
    return Math.min(this.pAtT(t) - this.skip + win.dur, this.total)
  }

  /** the window block in playback seconds, or null */
  block(): [number, number] | null {
    return this.win && this.reachesWindow ? [this.pw0, this.pw0 + this.win.dur] : null
  }
}

/** The ghost (another design on the same seed): where it was at mission time t. */
export function ghostAt(tr: Trace, t: number): { x: number; soc: number; done: boolean } {
  const [k, f] = seek(tr.T, t)
  return { x: lerp(tr.X[k - 1] ?? 0, tr.X[k] ?? 0, f), soc: lerp(tr.S[k - 1] ?? 1, tr.S[k] ?? 1, f), done: t >= tr.T[tr.T.length - 1] }
}

/** Runs saved before the playthrough data: one seed rebuilt from the worst-seed SoC trace. */
export function fallbackPlay(e: RunEntry, seed: number): PlaySeed {
  const tr = e.trace.length ? e.trace : [[0, 0, 1] as [number, number, number]]
  const t0 = tr[0][1]
  const fail = !e.sim.robust_success
  const end = tr[tr.length - 1]
  return {
    seed: e.sim.fail_seed ?? seed,
    mode: e.sim.mode,
    score: e.sim.score,
    distance_m: e.sim.distance_m,
    time_h: end[1] - t0,
    t: tr.map((r) => Math.round((r[1] - t0) * 100)),
    x: tr.map((r) => Math.round(r[0])),
    s: tr.map((r) => Math.round(r[2] * 1000)),
    a: tr.map((r, i) => (i && r[0] > tr[i - 1][0] ? '1' : '0')).join(''),
    events: [
      { k: 'start', x: 0, t: 0, label: 'Start' },
      fail ? { k: 'fail', x: e.sim.fail_x_m ?? e.sim.distance_m, t: end[1] - t0, label: e.sim.mode } : { k: 'finish', x: e.sim.distance_m, t: end[1] - t0, label: 'Finished' },
    ],
    fail: fail
      ? { mode: e.sim.mode, what: e.sim.mode, x_m: e.sim.fail_x_m ?? e.sim.distance_m, t_h: end[1] - t0, seg: e.sim.fail_seg ?? 0, classes: e.sim.fail_terrain, why: [], parts: [], evidence: [] }
      : null,
    out: null,
  }
}

/** A track for runs without per-seed tracks: the header's route profile, no bands. */
export const fallbackTrack = (h: RunHeader): Track => ({
  seed: h.seed, length_m: h.route.length_m, segment_m: h.route.segment_m, x_m: h.route.x_m, elevation_m: h.route.elevation_m,
  bands: {}, labels: {}, rocks: [], stops: [],
})

export const playsOf = (e: RunEntry, h: RunHeader): PlaySeed[] => e.play?.length ? e.play : [fallbackPlay(e, h.seed)]
export const trackOf = (h: RunHeader, seed: number): Track => h.tracks?.find((t) => t.seed === seed) ?? fallbackTrack(h)

/** "sol 3, 6.2 h" (hours after that sol's sunrise; the run starts 1 h after sunrise of sol 0) */
export function clock(t: number, solH?: number): string {
  if (!solH) return `${t.toFixed(1)} h`
  const tt = t + 1
  const sol = Math.floor(tt / solH)
  return `sol ${sol}, ${(tt - sol * solH).toFixed(1)} h`
}
/** elapsed time: "5.2 h" or "12.4 sols" */
export const elapsed = (t: number, solH?: number) => (solH && t >= 2 * solH ? `${(t / solH).toFixed(1)} sols` : `${t.toFixed(1)} h`)
