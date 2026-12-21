import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Proposer, StudioDrive, StudioIndex, StudioRoute, StudioScenario, StudioStep } from '../types'
import { MODE_LABEL, shortName } from '../format'
import StudioTimeline from './StudioTimeline'
import { changeText, driveWord, PROPOSER_LABEL } from '../studio'

/* Design Studio: drive a design, see how it did, let the proposers pick one change, drive
 * again. Replay reads precomputed sequences (scripts/web/export_studio.py); Live streams them
 * from `rover-sim serve` as each step is simulated. */

const StudioDrive3D = lazy(() => import('./StudioDrive3D'))

const API = (() => {
  try {
    return localStorage.getItem('bogie-api') || 'http://127.0.0.1:8765'
  } catch {
    return 'http://127.0.0.1:8765'
  }
})()
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const SCENARIO_LABEL: Record<string, string> = { crippled: 'Crippled Perseverance', random: 'Random failing design' }

const cache = new Map<string, Promise<unknown>>()
function getJSON<T>(url: string): Promise<T> {
  let p = cache.get(url)
  if (!p) {
    p = fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
      return r.json()
    })
    p.catch(() => cache.delete(url))
    cache.set(url, p)
  }
  return p as Promise<T>
}

/** Is `rover-sim serve` running? Short timeout so the page never waits on it. Probed when the
 * user asks for Live (not on load), so pages without the server log no failed requests. */
async function probeServer(): Promise<boolean> {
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
}

/** Whole-route profile with the drive window, where the step stopped, and its battery trace. */
function RouteStrip({ route, step }: { route: StudioRoute; step: StudioStep }) {
  const W = 720, H = 96, pad = 6
  const L = route.length_m || 1
  const zs = route.elevation_m
  const zmin = Math.min(...zs), zmax = Math.max(...zs)
  const X = (x: number) => pad + (x / L) * (W - 2 * pad)
  const Z = (z: number) => 14 + (1 - (z - zmin) / Math.max(zmax - zmin, 1)) * (H - 40)
  const prof = route.x_m.map((x, i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Z(zs[i]).toFixed(1)}`).join('')
  const S = (s: number) => H - 6 - s * (H - 30)
  const soc = step.trace.map(([x, , s], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${S(s).toFixed(1)}`).join('')
  const w0 = X(route.window.start_m), w1 = X(route.window.start_m + route.window.length_m)
  const fail = step.result.mode === 'SUCCESS' ? null : step.result.fail_x_m
  return (
    <figure className="rs">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Route profile, ${Math.round(L)} m; drive window at ${route.window.start_m} m; ${fail === null ? 'finished' : `stopped at ${Math.round(fail ?? 0)} m`}`}>
        <rect className="rs-window" x={w0} y={4} width={Math.max(w1 - w0, 2)} height={H - 8} />
        <path className="strip-contour" d={`${prof}L${X(L)},${H}L${X(0)},${H}Z`} style={{ fill: 'var(--ground)' }} />
        <path className="rs-soc" d={soc} />
        {fail !== null && fail !== undefined && <line className="strip-stopbar" x1={X(fail)} x2={X(fail)} y1={6} y2={H - 4} />}
        {fail === null && <line className="strip-finish" x1={X(L) - 1} x2={X(L) - 1} y1={6} y2={H - 4} />}
      </svg>
      <figcaption className="strip-axis">
        <span>0 m</span>
        <span>
          <i className="rs-key rs-key-w" /> MuJoCo window · <i className="rs-key rs-key-s" /> battery (fast sim)
          {route.real_route ? ' · real DTM route' : ''}
        </span>
        <span>{Math.round(L).toLocaleString()} m</span>
      </figcaption>
    </figure>
  )
}

function StepDetail({ step, next }: { step: StudioStep; next: StudioStep | null }) {
  const r = step.result
  const p = step.prediction
  const ds = step.drive_summary ?? (step.drive ? step.drive.result : undefined)
  return (
    <aside className="sd-detail" aria-live="polite">
      <p className="sd-kicker">
        Step {step.index}
        {step.proposer && <span className={`st-badge p-${step.proposer}`}>{PROPOSER_LABEL[step.proposer]}</span>}
      </p>
      <h2 className="sd-change">{changeText(step.change)}</h2>
      <p className="sd-why">{step.rationale}</p>
      <dl className="margins sd-nums">
        <div><dt>Predicted</dt><dd>{p ? <>{p.mean.toFixed(2)} <small>[{p.lo.toFixed(2)}–{p.hi.toFixed(2)}]</small></> : '–'}</dd></div>
        <div><dt>Simulated</dt><dd><b>{r.score.toFixed(3)}</b></dd></div>
        <div><dt>Outcome</dt><dd><span className={`mode m-${r.mode}`}>{r.mode === 'SUCCESS' ? 'Completed' : `${MODE_LABEL[r.mode]} at ${Math.round(r.distance_m)} m`}</span></dd></div>
        <div><dt>Mass</dt><dd>{step.mass_kg.toFixed(0)} kg</dd></div>
        <div><dt>Min charge</dt><dd>{Math.round(r.energy_margin * 100)}%</dd></div>
        <div><dt>Tip margin</dt><dd>{r.stability_margin_deg.toFixed(0)}°</dd></div>
        {ds && <div className="wide"><dt>MuJoCo window</dt><dd>{driveWord[ds.outcome] ?? ds.outcome}, {ds.distance_m.toFixed(1)} m, max roll {ds.max_roll_deg.toFixed(0)}°</dd></div>}
      </dl>
      {step.considered.length > 0 && (
        <details className="sd-more">
          <summary>Changes tried this step ({step.considered.length})</summary>
          <ul>
            {step.considered.map((c, i) => (
              <li key={i} className={c.label === (step.change ? step.considered.find((x) => x.change === step.change)?.label : '') ? 'on' : ''}>
                <span>{changeText(c.change)}</span>
                <span className="muted">
                  {c.proposers.map((x: Proposer) => PROPOSER_LABEL[x]).join(' + ')}
                  {c.pred && ` · pred ${c.pred.mean.toFixed(2)}`}
                  {c.sim && ` · sim ${c.sim.score.toFixed(2)} ${c.sim.mode === 'SUCCESS' ? '✓' : MODE_LABEL[c.sim.mode]}`}
                </span>
              </li>
            ))}
          </ul>
        </details>
      )}
      {step.diagnosis && (
        <details className="sd-more">
          <summary>Diagnosis of the previous design</summary>
          <ul>{step.diagnosis.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </details>
      )}
      {next && <p className="fine">Next: {changeText(next.change)}</p>}
    </aside>
  )
}

interface Props {
  missionId: string
  missionNames: Record<string, string>
  onMission: (id: string) => void
}

export default function Studio({ missionId, missionNames, onMission }: Props) {
  const [server, setServer] = useState<boolean | null>(null)
  const [index, setIndex] = useState<StudioIndex | null>(null)
  const [indexErr, setIndexErr] = useState<string | null>(null)
  const [scenarioId, setScenarioId] = useState('crippled')
  const [source, setSource] = useState<'replay' | 'live'>('replay')
  const [scen, setScen] = useState<StudioScenario | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [active, setActive] = useState(0)
  const [drive, setDrive] = useState<StudioDrive | null>(null)
  const [driveErr, setDriveErr] = useState<string | null>(null)
  const [auto, setAuto] = useState(!reduced())
  const [speed, setSpeed] = useState(4)
  const [liveBusy, setLiveBusy] = useState(false)
  const [swap, setSwap] = useState<StudioStep | null>(null)
  const swapTimer = useRef<number | undefined>(undefined)

  useEffect(() => {
    getJSON<StudioIndex>('./data/studio/index.json').then(setIndex).catch((e: Error) => setIndexErr(e.message))
  }, [])

  const entry = index?.missions.find((m) => m.id === missionId) ?? null
  const scenarios = entry?.scenarios.map((s) => s.id) ?? ['crippled', 'random']

  // replay: load the precomputed sequence
  useEffect(() => {
    if (source !== 'replay') return
    setScen(null)
    setErr(null)
    setActive(0)
    const s = entry?.scenarios.find((x) => x.id === scenarioId) ?? entry?.scenarios[0]
    if (!s) return
    let live = true
    getJSON<StudioScenario>(`./data/studio/${s.file}`)
      .then((d) => live && setScen(d))
      .catch((e: Error) => live && setErr(e.message))
    return () => { live = false }
  }, [source, entry, scenarioId])

  // live: stream steps from rover-sim serve
  useEffect(() => {
    if (source !== 'live') return
    setScen(null)
    setErr(null)
    setActive(0)
    setLiveBusy(true)
    const es = new EventSource(`${API}/api/iterate?mission=${encodeURIComponent(missionId)}&scenario=${scenarioId}&steps=8&drives=1`)
    let head: Omit<StudioScenario, 'steps'> | null = null
    es.addEventListener('header', (e) => {
      head = JSON.parse((e as MessageEvent).data)
      setScen({ ...(head as Omit<StudioScenario, 'steps'>), steps: [] })
    })
    es.addEventListener('step', (e) => {
      const st = JSON.parse((e as MessageEvent).data) as StudioStep
      setScen((cur) => (cur ? { ...cur, steps: [...cur.steps, st] } : cur))
    })
    es.addEventListener('done', () => { setLiveBusy(false); es.close() })
    es.addEventListener('error', (e) => {
      const data = (e as MessageEvent).data
      setErr(data ? JSON.parse(data).error : 'Lost the connection to rover-sim serve.')
      setLiveBusy(false)
      es.close()
    })
    return () => es.close()
  }, [source, missionId, scenarioId])

  const steps = useMemo(() => scen?.steps ?? [], [scen])
  const step = steps[Math.min(active, Math.max(steps.length - 1, 0))] ?? null

  // the active step's drive (embedded in live mode, a lazy file in replay)
  useEffect(() => {
    setDrive(null)
    setDriveErr(null)
    if (!step) return
    if (step.drive) { setDrive(step.drive); return }
    if (!step.drive_file) return
    let live = true
    getJSON<StudioDrive>(`./data/studio/${step.drive_file}`)
      .then((d) => live && setDrive(d))
      .catch((e: Error) => live && setDriveErr(e.message))
    // prefetch the next drive so auto-play does not stall
    const nx = steps[active + 1]
    if (nx?.drive_file) getJSON(`./data/studio/${nx.drive_file}`).catch(() => {})
    return () => { live = false }
  }, [step, steps, active])

  const advance = useCallback(() => {
    if (!auto) return
    const nx = steps[active + 1]
    if (!nx) return
    window.clearTimeout(swapTimer.current)
    if (reduced()) { setActive(active + 1); return }
    setSwap(nx)
    swapTimer.current = window.setTimeout(() => { setSwap(null); setActive(active + 1) }, 1800)
  }, [auto, steps, active])
  useEffect(() => () => window.clearTimeout(swapTimer.current), [])

  // steps without a drive: hold for a moment, then move on
  useEffect(() => {
    if (!auto || !step || step.drive || step.drive_file) return
    const t = window.setTimeout(advance, 2500)
    return () => window.clearTimeout(t)
  }, [auto, step, advance])

  const pick = (i: number) => { window.clearTimeout(swapTimer.current); setSwap(null); setActive(i) }
  const name = missionNames[missionId] ?? scen?.mission.name ?? missionId
  const noReplay = index && !entry && source === 'replay'

  return (
    <section className="work studio">
      <header className="work-head studio-head">
        <div>
          <h1>{shortName(name)}</h1>
          <p className="lede">
            Drive a design, see where it fails, change one part, drive again. Every change is checked in the simulator before it's kept.
          </p>
        </div>
        <div className="studio-ctl">
          <div className="seg" role="group" aria-label="Starting design">
            {scenarios.map((s) => (
              <button key={s} type="button" className={s === scenarioId ? 'on' : ''} aria-pressed={s === scenarioId} onClick={() => setScenarioId(s)}>
                {SCENARIO_LABEL[s] ?? s}
              </button>
            ))}
          </div>
          <div className="seg" role="group" aria-label="Source">
            <button type="button" className={source === 'replay' ? 'on' : ''} aria-pressed={source === 'replay'} onClick={() => setSource('replay')}>Replay</button>
            <button
              type="button"
              className={source === 'live' ? 'on' : ''}
              aria-pressed={source === 'live'}
              title="Run the iteration now on rover-sim serve"
              onClick={() => probeServer().then((ok) => { setServer(ok); if (ok) setSource('live') })}
            >
              Live{liveBusy ? '…' : ''}
            </button>
          </div>
        </div>
      </header>

      {server === false && (
        <p className="fine studio-hint" role="status">
          Live runs need the local server: run <code>rover-sim serve</code> (127.0.0.1:8765), then choose Live again.
        </p>
      )}
      {indexErr && source === 'replay' && (
        <div className="empty" role="alert">
          <p><strong>No Studio replays exported.</strong> {indexErr}</p>
          <p>Run <code>python scripts/web/export_studio.py</code>, or start <code>rover-sim serve</code> and choose Live.</p>
        </div>
      )}
      {noReplay && (
        <div className="empty">
          <p><strong>No precomputed replay for this mission.</strong> Open one of these, or choose Live to run it now (needs <code>rover-sim serve</code>):</p>
          <p className="studio-alt">
            {index.missions.map((m) => (
              <button key={m.id} type="button" className="btn" onClick={() => onMission(m.id)}>{shortName(missionNames[m.id] ?? m.name)}</button>
            ))}
          </p>
        </div>
      )}
      {err && <div className="empty" role="alert"><p><strong>Couldn't load this run.</strong> {err}</p></div>}
      {!scen && !err && !noReplay && !indexErr && <p className="loading" aria-live="polite">{source === 'live' ? 'Starting the live run…' : 'Loading iterations…'}</p>}

      {scen && step && (
        <>
          <div className="studio-main">
            <div className="studio-stage">
              {drive ? (
                <Suspense fallback={<div className="sd3-ph">Loading 3D view…</div>}>
                  <StudioDrive3D drive={drive} geometry={step.geometry} route={scen.route} step={step} autoplay={auto} speed={speed} onSpeed={setSpeed} onEnd={advance} />
                </Suspense>
              ) : (
                <div className="sd3-ph">{driveErr ? `Drive not available: ${driveErr}` : step.drive_file || source === 'live' ? 'Loading drive…' : 'No MuJoCo drive recorded for this step (fast-sim result only).'}</div>
              )}
              {swap && (
                <div className="sd-swap" role="status">
                  <span className="fine">Step {swap.index} · {swap.proposer ? PROPOSER_LABEL[swap.proposer] : ''}</span>
                  <b>{changeText(swap.change)}</b>
                </div>
              )}
              <div className="studio-bar">
                <label className="check">
                  <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto-play iterations
                </label>
                <span className="fine">
                  Same {scen.route.window.length_m} m stretch for every step: the route's hardest window, from {scen.route.window.start_m} m.
                </span>
              </div>
            </div>
            <StepDetail step={step} next={steps[active + 1] ?? null} />
          </div>
          <RouteStrip route={scen.route} step={step} />
          <StudioTimeline steps={steps} active={active} onPick={pick} pending={source === 'live' && liveBusy} />
          <p className="fine studio-limits">
            Scores come from the fast simulator over the full route; the 3D view replays a MuJoCo drive of the CAD-built rover over one window, so energy and thermal failures show in the battery trace, not in the drive.
            {scen.model_notes.length > 0 && <> Models: {scen.model_notes.join('; ')}.</>}
          </p>
        </>
      )}
    </section>
  )
}
