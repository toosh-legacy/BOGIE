import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { PastMission, StudioDrive, StudioIndex } from '../types'
import { MODE_LABEL, shortName } from '../format'
import RunPlayer from './RunPlayer'
import {
  getJSON, getMissions, getRun, listRuns, serverUp, startRun, streamRun, STOP_TEXT,
  type MissionInfo, type RunFinal, type RunHeader, type RunIteration, type RunRow,
} from '../runs'

/* Mission view: choose a mission, run a simulation (random start, then surrogate vs critic
 * part swaps, up to 10 iterations), watch every simulated design drive. Subsections: the
 * mission's design gallery and the repair cases. */

export type MissionTab = 'run' | 'gallery' | 'repairs'
const TABS: { id: MissionTab; label: string }[] = [
  { id: 'run', label: 'Run simulation' },
  { id: 'gallery', label: 'Design gallery' },
  { id: 'repairs', label: 'Repair cases' },
]

const pct = (v: number) => (v > 0 && v < 0.005 ? '<1%' : `${Math.round(v * 100)}%`)
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)
const when = (iso: string) => iso.replace('T', ' ').slice(0, 16)

function Suspects({ m, max = 8 }: { m: MissionInfo; max?: number }) {
  return (
    <ul className="chips" aria-label="Terrain on this route">
      {m.suspects.slice(0, max).map((s) => (
        <li key={s.cls} className={`chip t-${s.cls}`}>{s.label} <small>{pct(s.share)}</small></li>
      ))}
    </ul>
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
                <Suspects m={m} max={4} />
                <span className="mcard-f fine">
                  {p ? <>Past designs finish {pct(p.success_rate)}{p.key_hazard ? ` · main hazard ${MODE_LABEL[p.key_hazard]}` : ''}</> : 'No past designs exported'}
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

function SavedRuns({ runs, missionId }: { runs: RunRow[]; missionId: string }) {
  if (!runs.length) return <p className="fine">No saved runs for this mission yet.</p>
  return (
    <div className="table-wrap">
      <table className="past runs-t">
        <thead><tr><th>Run</th><th className="num">Seed</th><th className="num">Iterations</th><th>Stop</th><th className="num">Score</th><th>Outcome</th></tr></thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id}>
              <th><a href={`#/mission/${missionId}/run/${r.id}`}>{when(r.created_at)}</a></th>
              <td className="num">{r.seed}</td>
              <td className="num">{r.n_iterations}</td>
              <td>{r.status === 'done' ? STOP_TEXT[r.stop_reason ?? '']?.split(':')[0] ?? r.stop_reason : r.status}</td>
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
}

export default function MissionView({ missionId, tab, runId, gallery, repairs }: Props) {
  const [live, setLive] = useState<boolean | null>(null)
  const [missions, setMissions] = useState<MissionInfo[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [past, setPast] = useState<Record<string, PastMission>>({})
  const [runs, setRuns] = useState<RunRow[]>([])
  const [busy, setBusy] = useState(false)
  const [startErr, setStartErr] = useState<string | null>(null)

  useEffect(() => { serverUp().then(setLive) }, [])
  useEffect(() => {
    if (live === null) return
    getMissions(live).then(setMissions).catch((e: Error) => setErr(e.message))
    listRuns({}, live).then((l) => setRuns(l.runs)).catch(() => setRuns([]))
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

  if (err) return <div className="empty" role="alert"><p><strong>Couldn’t load the missions.</strong> {err}</p><p>Start <code>rover-sim serve</code>, or export the snapshot with <code>python scripts/web/seed_runs.py</code>.</p></div>
  if (!missions) return <p className="loading" aria-live="polite">Loading missions…</p>
  if (!missionId || !m) return <Picker missions={missions} past={past} counts={counts} />

  const run = async () => {
    setBusy(true)
    setStartErr(null)
    try {
      const ok = await serverUp(true)
      setLive(ok)
      if (!ok) return
      const id = await startRun(m.id)
      location.hash = `#/mission/${m.id}/run/${id}`
    } catch (e) {
      setStartErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const mine = runs.filter((r) => r.mission === m.id)
  const p = past[m.id]

  return (
    <section className="work mission">
      <header className="mhead">
        <div className="mhead-t">
          <p className="kicker"><a href="#/mission">All missions</a> / {cap(m.body)}{m.distance_m ? ` · ${(m.distance_m / 1000).toFixed(1)} km route` : ''}</p>
          <h1>{shortName(m.name)}</h1>
          <Suspects m={m} />
          {p && <p className="fine">Past designs on this route finish {pct(p.success_rate)} of the time{p.key_hazard ? `; the most common failure is ${MODE_LABEL[p.key_hazard].toLowerCase()}` : ''}.</p>}
        </div>
        <div className="mhead-a">
          <button type="button" className="btn btn-primary" onClick={run} disabled={busy}>{busy ? 'Starting…' : 'Run simulation'}</button>
          {live === false && <p className="fine">Live runs need the local server: <code>rover-sim serve</code>. Saved runs below play from the snapshot.</p>}
          {live && <p className="fine">Up to 10 iterations; saved to SQLite on the server.</p>}
          {startErr && <p className="fine" role="alert">{startErr}</p>}
        </div>
      </header>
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
          <div className="mrun-empty">
            <p className="lede">
              A run starts from a random valid design, then lets two proposers suggest one part swap each: the <b>surrogate</b> (a trained
              network ranking every single change by its conformal lower bound) and the <b>critic</b> (diagnosis of where and why the design fails).
              Both are simulated on three terrain seeds; the better one is kept if it improves the score. Up to 10 iterations, or until neither can improve a design that finishes.
            </p>
            <h2 className="h-sub">Saved runs</h2>
            <SavedRuns runs={mine} missionId={m.id} />
          </div>
        )
      )}
      {tab === 'gallery' && <div className="subview">{gallery}</div>}
      {tab === 'repairs' && <div className="subview">{repairs}</div>}
    </section>
  )
}
