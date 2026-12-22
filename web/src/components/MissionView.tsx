import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { PastMission, StudioDrive, StudioIndex, Terrain } from '../types'
import { MODE_LABEL, shortName } from '../format'
import RunPlayer from './RunPlayer'
import {
  bestRun, getJSON, getMissions, getRun, ITER_CHOICES, listRuns, runStatusText, serverUp, startRun, streamRun,
  type MissionInfo, type RunFinal, type RunHeader, type RunIteration, type RunRow,
} from '../runs'

/* Mission view: a mission opens on its best saved run, playing the best design over the whole
 * route; run a new simulation (random start, then surrogate vs critic proposals of one to three
 * part swaps, up to 10 iterations); pick another mission at #/missions. Subsections: the mission's
 * design gallery and the repair cases. */

const LAST = 'bogie-mission'
const remember = (id: string) => { try { localStorage.setItem(LAST, id) } catch { /* storage blocked */ } }
const recall = () => { try { return localStorage.getItem(LAST) } catch { return null } }

export type MissionTab = 'run' | 'gallery' | 'repairs'
const TABS: { id: MissionTab; label: string }[] = [
  { id: 'run', label: 'Run simulation' },
  { id: 'gallery', label: 'Design gallery' },
  { id: 'repairs', label: 'Repair cases' },
]

const pct = (v: number) => (v > 0 && v < 0.005 ? '<1%' : `${Math.round(v * 100)}%`)
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)
const when = (iso: string) => iso.replace('T', ' ').slice(0, 16)

/** The base surface (covers the whole route) reads as text; the chips are the hazards and their share. */
function Suspects({ m, max = 8 }: { m: MissionInfo; max?: number }) {
  const base = m.suspects.filter((s) => s.share >= 0.99)
  const haz = m.suspects.filter((s) => s.share < 0.99 && s.share >= 0.005).slice(0, max)
  return (
    <div className="terrain">
      {base.length > 0 && <span className="terrain-base">{base.map((s) => s.label).join(', ')} surface</span>}
      <ul className="chips" aria-label="Hazards on this route, share of the route">
        {haz.map((s) => (
          <li key={s.cls} className={`chip t-${s.cls}`}>{s.label} <small>{pct(s.share)}</small></li>
        ))}
      </ul>
    </div>
  )
}

/** Elevation profile of the mission route, rock fields marked underneath. */
function MiniProfile({ id }: { id: string }) {
  const [t, setT] = useState<Terrain | null>(null)
  useEffect(() => {
    let ok = true
    getJSON<Terrain>(`./data/missions/${id}/terrain.json`).then((x) => ok && setT(x)).catch(() => {})
    return () => { ok = false }
  }, [id])
  const W = 300, H = 40
  if (!t || t.x_m.length < 2) return <span className="mprof" aria-hidden="true" />
  const L = t.x_m[t.x_m.length - 1] || 1
  const lo = Math.min(...t.elevation_m), hi = Math.max(...t.elevation_m), span = Math.max(hi - lo, 1)
  const X = (x: number) => (x / L) * W
  const Y = (z: number) => H - 8 - ((z - lo) / span) * (H - 12)
  const line = t.x_m.map((x, i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(t.elevation_m[i]).toFixed(1)}`).join('')
  return (
    <svg className="mprof" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`Route elevation, ${Math.round(span)} m of relief`}>
      <path className="mprof-g" d={`${line}L${W},${H}L0,${H}Z`} />
      <path className="mprof-l" d={line} />
      {t.rock_field.map((on, i) => on ? <rect key={i} className="mprof-r" x={X(i * t.segment_m)} y={H - 3} width={Math.max(X(t.segment_m), 1)} height={3} /> : null)}
    </svg>
  )
}

function Picker({ missions, past, counts }: { missions: MissionInfo[]; past: Record<string, PastMission>; counts: Record<string, number> }) {
  return (
    <section className="work">
      <header className="work-head">
        <div>
          <h1>Choose a mission</h1>
          <p className="lede">Each mission is a route on a real or modelled surface. The chips are the terrain it throws at a rover, with their share of the route.</p>
        </div>
      </header>
      <ul className="mcards">
        {missions.map((m) => {
          const p = past[m.id]
          return (
            <li key={m.id}>
              <a className="mcard" href={`#/mission/${m.id}`}>
                <span className="mcard-h">
                  <b>{shortName(m.name)}</b>
                  <span className="muted">{cap(m.body)}{m.distance_m ? ` · ${(m.distance_m / 1000).toFixed(1)} km` : ''}</span>
                </span>
                <MiniProfile id={m.id} />
                <Suspects m={m} max={4} />
                <span className="mcard-f fine">
                  {p ? <>Past designs finish {pct(p.success_rate)}{p.key_hazard ? ` · main hazard ${MODE_LABEL[p.key_hazard].toLowerCase()}` : ''}</> : 'No past designs exported'}
                  {counts[m.id] ? ` · ${counts[m.id]} saved run${counts[m.id] > 1 ? 's' : ''}` : ''}
                </span>
              </a>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

/** A run's iterations: streamed live from the server, or loaded from the store / snapshot. */
function RunSession({ runId, live, terrainLabel }: { runId: string; live: boolean; terrainLabel: (c: string) => string }) {
  const [header, setHeader] = useState<RunHeader | null>(null)
  const [its, setIts] = useState<RunIteration[]>([])
  const [final, setFinal] = useState<RunFinal | null>(null)
  const [drives, setDrives] = useState<Record<string, StudioDrive>>({})
  const [running, setRunning] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    setHeader(null); setIts([]); setFinal(null); setDrives({}); setErr(null)
    let ok = true
    const replay = () =>
      getRun(runId, false)
        .then((r) => {
          if (!ok) return
          setHeader(r.header)
          setIts(r.iterations)
          if (r.status === 'incomplete') setErr('This run was interrupted when the server stopped; drives not recorded by then are missing.')
          else if (r.status === 'searching' || r.status === 'recording' || r.status === 'running') setErr('This run is still in progress on another server session; showing what is saved so far.')
          setFinal({ stop_reason: r.stop_reason, n_iterations: r.n_iterations, best_score: r.best_score, best_design_hash: r.best_design_hash, best_mode: r.best_mode })
        })
        .catch((e: Error) => ok && setErr(e.message))
    if (!live) {
      setRunning(false)
      replay()
      return () => { ok = false }
    }
    setRunning(true)
    let gotHeader = false
    const close = streamRun(runId, {
      header: (h) => { gotHeader = true; setHeader(h) },
      iteration: (it) => setIts((cur) => [...cur.filter((x) => x.idx !== it.idx), it]),
      summary: setFinal,
      drive: (d) => setDrives((cur) => ({ ...cur, [`${d.idx}-${d.role}`]: d.drive })),
      done: (f) => { setFinal(f); setRunning(false) },
      error: (msg) => {
        setRunning(false)
        if (gotHeader) setErr(msg)
        else replay() // not on this server (a snapshot run): play the snapshot
      },
    })
    return () => { ok = false; close() }
  }, [runId, live])

  if (err && !header) return <div className="empty" role="alert"><p><strong>Couldn’t load this run.</strong> {err}</p></div>
  if (!header) return <p className="loading" aria-live="polite">{live ? 'Starting the run…' : 'Loading the run…'}</p>
  return (
    <>
      {err && <p className="fine" role="alert">{err}</p>}
      <RunPlayer runId={runId} header={header} iterations={its} final={final} liveDrives={drives} running={running} live={live} terrainLabel={terrainLabel} />
    </>
  )
}

function SavedRuns({ runs, missionId, playing }: { runs: RunRow[]; missionId: string; playing?: string | null }) {
  if (!runs.length) return <p className="fine">No saved runs for this mission yet.</p>
  return (
    <div className="table-wrap">
      <table className="past runs-t">
        <thead><tr><th>Run</th><th className="num">Seed</th><th className="num">Iterations</th><th>Stop</th><th className="num">Score</th><th>Outcome</th></tr></thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} className={r.id === playing ? 'on' : undefined}>
              <th><a href={`#/mission/${missionId}/run/${r.id}`} aria-current={r.id === playing ? 'true' : undefined}>{when(r.created_at)}</a>{r.id === playing && <small className="muted"> · playing</small>}</th>
              <td className="num">{r.seed}</td>
              <td className="num">{r.n_iterations}</td>
              <td className={r.status === 'done' ? undefined : `st-${r.status}`}>{runStatusText(r)}</td>
              <td className="num code">{r.start_score?.toFixed(2)} → {r.best_score?.toFixed(2)}</td>
              <td>{r.best_mode && <span className={`mode m-${r.best_mode}`}>{MODE_LABEL[r.best_mode]}</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

interface Props {
  missionId: string | null
  tab: MissionTab
  runId: string | null
  gallery: ReactNode
  repairs: ReactNode
  /** #/missions: show the picker */
  pick?: boolean
}

export default function MissionView({ missionId, tab, runId, gallery, repairs, pick = false }: Props) {
  const [live, setLive] = useState<boolean | null>(null)
  const [missions, setMissions] = useState<MissionInfo[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [past, setPast] = useState<Record<string, PastMission>>({})
  const [runs, setRuns] = useState<RunRow[]>([])
  const [busy, setBusy] = useState(false)
  const [startErr, setStartErr] = useState<string | null>(null)

  const [retrying, setRetrying] = useState(false)
  const [runsLoaded, setRunsLoaded] = useState(false)
  const [maxIter, setMaxIter] = useState<number>(10)

  useEffect(() => { serverUp().then(setLive) }, [])
  const retry = () => {
    setRetrying(true)
    serverUp(true).then(setLive).finally(() => setRetrying(false))
  }
  useEffect(() => {
    if (live === null) return
    getMissions(live).then(setMissions).catch((e: Error) => setErr(e.message))
    listRuns({}, live).then((l) => setRuns(l.runs)).catch(() => setRuns([])).finally(() => setRunsLoaded(true))
  }, [live, runId])
  useEffect(() => {
    getJSON<StudioIndex>('./data/studio/index.json')
      .then((ix) => setPast(Object.fromEntries((ix.past ?? []).map((p) => [p.id, p]))))
      .catch(() => {})
  }, [])

  const labels = useMemo(() => {
    const out: Record<string, string> = { open_ground: 'Open ground' }
    for (const m of missions ?? []) for (const s of m.suspects) out[s.cls] = s.label
    return out
  }, [missions])
  const counts = useMemo(() => runs.reduce<Record<string, number>>((a, r) => ({ ...a, [r.mission]: (a[r.mission] ?? 0) + 1 }), {}), [runs])
  const m = missions?.find((x) => x.id === missionId) ?? null
  useEffect(() => { if (m) remember(m.id) }, [m])
  // #/mission: the last mission viewed, else the mission whose best run scores highest
  useEffect(() => {
    if (pick || missionId || !missions || !runsLoaded) return
    const last = recall()
    const id = missions.some((x) => x.id === last) ? last : bestRun(runs)?.mission ?? missions[0]?.id
    if (id) location.replace(`#/mission/${id}`)
  }, [pick, missionId, missions, runs, runsLoaded])

  if (err) return <div className="empty" role="alert"><p><strong>Couldn’t load the missions.</strong> {err}</p><p>Start <code>rover-sim serve</code>, or export the snapshot with <code>python scripts/web/seed_runs.py</code>.</p></div>
  if (!missions) return <p className="loading" aria-live="polite">Loading missions…</p>
  if (!pick && !missionId) return <p className="loading" aria-live="polite">Opening the best run…</p>
  if (!missionId || !m) return <Picker missions={missions} past={past} counts={counts} />

  const run = async () => {
    setBusy(true)
    setStartErr(null)
    try {
      const ok = await serverUp(true)
      setLive(ok)
      if (!ok) return
      const id = await startRun(m.id, undefined, maxIter)
      location.hash = `#/mission/${m.id}/run/${id}`
    } catch (e) {
      setStartErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const mine = runs.filter((r) => r.mission === m.id)
  const best = bestRun(mine)
  const p = past[m.id]

  const offline = live === false
  const runBtn = (
    <div className="mrun-go">
      <label className="field iters">
        <span>Iterations</span>
        <select value={maxIter} onChange={(e) => setMaxIter(Number(e.target.value))} disabled={offline}>
          {ITER_CHOICES.map((n) => <option key={n} value={n}>Up to {n}</option>)}
        </select>
      </label>
      <button type="button" className={offline ? 'btn' : 'btn btn-primary'} onClick={run} disabled={busy || offline} aria-describedby={offline ? 'run-offline' : undefined}>
        {busy ? 'Starting…' : 'Run simulation'}
      </button>
    </div>
  )
  const offlineNote = offline && (
    <p className="fine one-line" id="run-offline">
      Live runs need <code>rover-sim serve</code> · saved runs play offline ·{' '}
      <button type="button" className="linkish" onClick={retry} disabled={retrying}>{retrying ? 'Checking…' : 'Retry'}</button>
    </p>
  )

  return (
    <section className="work mission">
      {runId ? (
        <header className="mhead compact">
          <h1><a href={`#/mission/${m.id}`}>{shortName(m.name)}</a></h1>
          <a className="fine mhead-all" href="#/missions">All missions</a>
          <Suspects m={m} />
          <div className="mhead-a">
            {runBtn}
            {offlineNote}
            {startErr && <p className="fine" role="alert">{startErr}</p>}
          </div>
        </header>
      ) : (
        <header className="mhead">
          <div className="mhead-t">
            <h1>{shortName(m.name)}</h1>
            <p className="fine mhead-meta"><a href="#/missions">All missions</a> · {cap(m.body)}{m.distance_m ? ` · ${(m.distance_m / 1000).toFixed(1)} km route` : ''}</p>
            <Suspects m={m} />
            {p && <p className="fine">Past designs on this route finish {pct(p.success_rate)} of the time{p.key_hazard ? `; the most common failure is ${MODE_LABEL[p.key_hazard].toLowerCase()}` : ''}.</p>}
          </div>
          <div className="mhead-a">
            {runBtn}
            {offlineNote}
            {live && <p className="fine">Stops early once neither proposer can improve; saved to SQLite on the server.</p>}
            {startErr && <p className="fine" role="alert">{startErr}</p>}
          </div>
        </header>
      )}
      <nav className="subnav" aria-label="Mission sections">
        {TABS.map((t) => (
          <a key={t.id} href={`#/mission/${m.id}${t.id === 'run' ? '' : `/${t.id}`}`} aria-current={tab === t.id ? 'page' : undefined}>{t.label}</a>
        ))}
      </nav>
      {tab === 'run' && (
        runId ? (
          <>
            <p className="fine back"><a href={`#/mission/${m.id}`}>← Runs for this mission</a></p>
            <RunSession key={runId} runId={runId} live={!!live} terrainLabel={(c) => labels[c] ?? c} />
          </>
        ) : (
          <div className="mrun-best">
            {best ? (
              <>
                <h2 className="h-sub">Best saved run <small className="muted code">seed {best.seed} · {best.start_score?.toFixed(2)} → {best.best_score?.toFixed(2)} · {runStatusText(best)}</small></h2>
                <RunSession key={best.id} runId={best.id} live={!!live} terrainLabel={(c) => labels[c] ?? c} />
              </>
            ) : null}
            <p className="lede">
              A run starts from a random valid design, then lets two proposers suggest one to three part swaps each: the <b>surrogate</b> (a trained
              network searching combinations of changes by their conformal lower bound) and the <b>critic</b> (diagnosis of where and why the design
              fails; it changes coupled parts together, such as battery and power, when single fixes stall).
              Both are simulated on three terrain seeds; the better one is kept if it improves the score. Up to 10 iterations, or until neither can improve a design that finishes.
            </p>
            <h2 className="h-sub">Saved runs</h2>
            <div className="mrun-saved"><SavedRuns runs={mine} missionId={m.id} playing={best?.id} /></div>
          </div>
        )
      )}
      {tab === 'gallery' && <div className="subview">{gallery}</div>}
      {tab === 'repairs' && <div className="subview">{repairs}</div>}
    </section>
  )
}
