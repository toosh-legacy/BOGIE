import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import type { StudioDrive, StudioStep } from '../types'
import { MODE_LABEL, SLOT_LABEL } from '../format'
import { getDrive, ROLE_LABEL, STOP_TEXT, type Role, type RunEntry, type RunFinal, type RunHeader, type RunIteration } from '../runs'

/* One mission run: iteration 0 is a random design; each later iteration pits the surrogate's
 * proposed change against the critic's, both simulated; the better is kept if it improves.
 * The 3D view plays each simulated design's MuJoCo drive over the same stretch of route. */

const StudioDrive3D = lazy(() => import('./StudioDrive3D'))
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const key = (idx: number, role: Role) => `${idx}-${role}`

const changeShort = (e: RunEntry) => {
  const c = e.change
  if (!c) return { slot: 'Random start', to: `${Object.keys(e.design.parts).length} parts, seeded` }
  if (c.kind === 'part') return { slot: SLOT_LABEL[c.slot] ?? c.slot, to: c.new_name, from: c.old_name }
  return { slot: c.name === 'drive_speed_frac' ? 'Drive speed' : 'Array tilt', to: `${c.new}`, from: `${c.old}` }
}

const outcomeText = (e: RunEntry) =>
  e.sim.robust_success ? 'Finishes every seed' : `${MODE_LABEL[e.sim.mode]} at ${Math.round(e.sim.distance_m)} m`

interface Props {
  runId: string | null
  header: RunHeader
  iterations: RunIteration[]
  final: RunFinal | null
  /** drives that arrived on the live stream */
  liveDrives: Record<string, StudioDrive>
  running: boolean
  live: boolean
  terrainLabel: (cls: string) => string
}

function ScoreChart({ its, maxIter, sel, onPick }: { its: RunIteration[]; maxIter: number; sel: string; onPick: (idx: number, role: Role) => void }) {
  const W = 360, H = 150, padL = 30, padR = 10, padT = 10, padB = 22
  const n = Math.max(maxIter, 1)
  const X = (i: number) => padL + (i * (W - padL - padR)) / n
  const Y = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * (H - padT - padB)
  const cur = its.map((it, i) => `${i ? 'L' : 'M'}${X(it.idx).toFixed(1)},${Y(it.current_score ?? it.entries[0].sim.score).toFixed(1)}`).join('')
  return (
    <svg className="rp-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Score by iteration: kept design (line), surrogate (squares) and critic (circles) proposals">
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line className="ch-grid" x1={padL} x2={W - padR} y1={Y(v)} y2={Y(v)} />
          <text className="ch-tick" x={padL - 5} y={Y(v) + 3} textAnchor="end">{v.toFixed(1)}</text>
        </g>
      ))}
      {Array.from({ length: n + 1 }, (_, i) => (
        <text key={i} className="ch-tick" x={X(i)} y={H - 6} textAnchor="middle">{i}</text>
      ))}
      <path className="st-line" d={cur} />
      {its.flatMap((it) =>
        it.entries.map((e) => {
          const dx = e.role === 'surrogate' ? -4 : e.role === 'critic' ? 4 : 0
          const x = X(it.idx) + dx, y = Y(e.sim.score)
          const on = sel === key(it.idx, e.role)
          const cls = `rp-pt r-${e.role}${e.won ? ' won' : ''}${on ? ' on' : ''}`
          return (
            <g key={key(it.idx, e.role)} className={cls} onClick={() => onPick(it.idx, e.role)}>
              <title>{`${it.idx} · ${ROLE_LABEL[e.role]} · ${e.sim.score.toFixed(3)}`}</title>
              {e.role === 'surrogate' ? <rect x={x - 3.5} y={y - 3.5} width={7} height={7} /> : <circle cx={x} cy={y} r={e.role === 'start' ? 4.5 : 3.8} />}
            </g>
          )
        }),
      )}
    </svg>
  )
}

function Card({ e, idx, on, onPick, drive }: { e: RunEntry; idx: number; on: boolean; onPick: () => void; drive: 'ready' | 'pending' | 'none' }) {
  const c = changeShort(e)
  return (
    <button type="button" className={`rp-card r-${e.role}${e.won ? ' won' : ''}${e.kept ? ' kept' : ''}${on ? ' on' : ''}`} aria-pressed={on} onClick={onPick}>
      <span className="rp-card-top">
        <span className={`st-badge p-${e.role}`}>{ROLE_LABEL[e.role]}</span>
        {idx > 0 && e.kept && <span className="rp-tag kept">kept</span>}
        {idx > 0 && e.won && !e.kept && <span className="rp-tag">better, not kept</span>}
        <span className={`rp-drive d-${drive}`} title={drive === 'ready' ? 'Animation ready' : drive === 'pending' ? 'Recording the MuJoCo drive…' : 'No drive'} aria-hidden="true" />
      </span>
      <span className="rp-change"><b>{c.slot}</b> <span>{c.from ? `${c.from} → ` : ''}{c.to}</span></span>
      <span className="rp-nums">
        {e.pred && <span title="Surrogate prediction, 90% interval">pred {e.pred.mean.toFixed(2)} <small>[{e.pred.lo.toFixed(2)}–{e.pred.hi.toFixed(2)}]</small></span>}
        <span><b>{e.sim.score.toFixed(3)}</b> <small>{e.sim.n_success}/{e.sim.per_seed.length} seeds</small></span>
      </span>
      <span className={`rp-out ${e.sim.robust_success ? 'ok' : 'bad'}`}>{outcomeText(e)}</span>
    </button>
  )
}

export default function RunPlayer({ runId, header, iterations, final, liveDrives, running, live, terrainLabel }: Props) {
  const [sel, setSel] = useState<{ idx: number; role: Role }>({ idx: 0, role: 'start' })
  const [fetched, setFetched] = useState<Record<string, StudioDrive>>({})
  const [driveErr, setDriveErr] = useState<string | null>(null)
  const [auto, setAuto] = useState(!reduced())
  const [winnersOnly, setWinnersOnly] = useState(false)
  const [speed, setSpeed] = useState(8)

  const seq = useMemo(
    () =>
      iterations.flatMap((it) =>
        it.entries.filter((e) => !winnersOnly || it.idx === 0 || e.won || (it.winner === 'tie' && e.role === 'surrogate')).map((e) => ({ idx: it.idx, role: e.role })),
      ),
    [iterations, winnersOnly],
  )
  const it = iterations.find((x) => x.idx === sel.idx) ?? iterations[0]
  const entry = it?.entries.find((e) => e.role === sel.role) ?? it?.entries[0]
  const k = it && entry ? key(it.idx, entry.role) : ''
  const drive = liveDrives[k] ?? fetched[k] ?? null
  const status = (idx: number, e: RunEntry): 'ready' | 'pending' | 'none' =>
    liveDrives[key(idx, e.role)] || fetched[key(idx, e.role)] || e.has_drive ? 'ready' : running ? 'pending' : 'none'

  // replay: fetch the selected drive (and prefetch the next one)
  useEffect(() => {
    setDriveErr(null)
    if (!runId || !it || !entry || liveDrives[k] || fetched[k] || !entry.has_drive) return
    let ok = true
    getDrive(runId, it.idx, entry.role, live)
      .then((d) => ok && setFetched((f) => ({ ...f, [k]: d })))
      .catch((e: Error) => ok && setDriveErr(e.message))
    const j = seq.findIndex((s) => s.idx === it.idx && s.role === entry.role)
    const nx = seq[j + 1]
    const ne = nx && iterations.find((x) => x.idx === nx.idx)?.entries.find((e) => e.role === nx.role)
    if (nx && ne?.has_drive) getDrive(runId, nx.idx, nx.role, live).catch(() => {})
    return () => { ok = false }
  }, [runId, it, entry, k, liveDrives, fetched, live, seq, iterations])

  const next = useCallback(() => {
    if (!auto) return
    const j = seq.findIndex((s) => s.idx === sel.idx && s.role === sel.role)
    const nx = seq[j + 1]
    if (nx) setSel(nx)
  }, [auto, seq, sel])

  // no animation for this entry (fast-sim only): hold briefly, then move on
  useEffect(() => {
    if (!auto || !entry || drive || (running && !entry.has_drive) || entry.has_drive) return
    const t = window.setTimeout(next, 1600)
    return () => window.clearTimeout(t)
  }, [auto, entry, drive, running, next])

  if (!it || !entry) return <p className="loading" aria-live="polite">Simulating the random start…</p>
  const step = { ...entry, index: it.idx } as unknown as StudioStep
  const c = changeShort(entry)
  const rounds = iterations.filter((x) => x.idx > 0)
  const sw = rounds.filter((x) => x.winner === 'surrogate').length, cw = rounds.filter((x) => x.winner === 'critic').length
  const start = iterations[0]?.entries[0]
  const best = final?.best_score ?? Math.max(...iterations.map((x) => x.current_score ?? 0))

  return (
    <div className="rp">
      <dl className="rp-summary">
        <div><dt>Status</dt><dd>{running ? <span className="rp-live">Running{final ? ' · recording drives' : ''}</span> : final?.stop_reason ? STOP_TEXT[final.stop_reason] ?? final.stop_reason : '–'}</dd></div>
        <div><dt>Iterations</dt><dd>{rounds.length} <small>of {header.max_iter}</small></dd></div>
        <div><dt>Score</dt><dd>{start?.sim.score.toFixed(3)} → <b>{best.toFixed(3)}</b></dd></div>
        <div><dt>Rounds won</dt><dd>Surrogate {sw} · Critic {cw}</dd></div>
        <div><dt>Seeds</dt><dd className="code">{header.seeds.join(', ')}</dd></div>
      </dl>

      <div className="rp-main">
        <div className="rp-stage">
          <p className="rp-caption" aria-live="polite">
            <span className="rp-n">{it.idx === 0 ? 'Start' : `Iteration ${it.idx}`}</span>
            <span className={`st-badge p-${entry.role}`}>{ROLE_LABEL[entry.role]}</span>
            <b>{c.slot}</b> <span className="muted">{c.from ? `${c.from} → ` : ''}{c.to}</span>
          </p>
          {drive ? (
            <Suspense fallback={<div className="sd3-ph">Loading 3D view…</div>}>
              <StudioDrive3D key={k} drive={drive} geometry={entry.geometry} route={header.route} step={step} autoplay={auto} speed={speed} onSpeed={setSpeed} onEnd={next} />
            </Suspense>
          ) : (
            <div className="sd3-ph">
              {driveErr ? `Drive not available: ${driveErr}` : entry.has_drive ? 'Loading drive…' : running ? 'Recording this design’s MuJoCo drive… (the fast-sim result is already in)' : 'No MuJoCo drive recorded for this design.'}
            </div>
          )}
          <div className="studio-bar">
            <label className="check"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto-play each simulation</label>
            <label className="check"><input type="checkbox" checked={winnersOnly} onChange={(e) => setWinnersOnly(e.target.checked)} /> Winners only</label>
            <span className="fine">Same {header.route.window.length_m} m stretch for every design: the route’s hardest window, from {header.route.window.start_m} m.</span>
          </div>
        </div>
        <aside className="rp-side">
          <ScoreChart its={iterations} maxIter={header.max_iter} sel={k} onPick={(idx, role) => setSel({ idx, role })} />
          <p className="rp-key fine"><i className="k-line" /> kept design <i className="k-sq" /> surrogate <i className="k-ci" /> critic · filled = round winner</p>
          <div className="rp-detail">
            <p className="sd-why">{entry.why}</p>
            <dl className="margins sd-nums">
              <div><dt>Predicted</dt><dd>{entry.pred ? <>{entry.pred.mean.toFixed(2)} <small>[{entry.pred.lo.toFixed(2)}–{entry.pred.hi.toFixed(2)}]</small></> : '–'}</dd></div>
              <div><dt>Simulated</dt><dd><b>{entry.sim.score.toFixed(3)}</b></dd></div>
              <div><dt>Mass</dt><dd>{entry.mass_kg.toFixed(0)} kg</dd></div>
              <div><dt>Min charge</dt><dd>{Math.round(entry.sim.energy_margin * 100)}%</dd></div>
              <div className="wide"><dt>Per seed</dt><dd className="rp-seeds">{entry.sim.per_seed.map((p) => <span key={p.seed} className={`mode m-${p.mode}`}>{p.mode === 'SUCCESS' ? '✓' : MODE_LABEL[p.mode]} <small>{p.score.toFixed(2)}</small></span>)}</dd></div>
              {entry.sim.fail_terrain.length > 0 && (
                <div className="wide"><dt>Failed on</dt><dd>{entry.sim.fail_terrain.map(terrainLabel).join(', ')} at {Math.round(entry.sim.fail_x_m ?? 0)} m (seed {entry.sim.fail_seed})</dd></div>
              )}
            </dl>
          </div>
        </aside>
      </div>

      <ol className="rp-iters" aria-label="Iterations">
        {iterations.map((x) => (
          <li key={x.idx} className={`rp-row${x.idx === 0 ? ' start' : ''}`}>
            <span className="rp-n">{x.idx === 0 ? '0' : x.idx}</span>
            {x.entries.map((e) => (
              <Card key={e.role} e={e} idx={x.idx} on={k === key(x.idx, e.role)} drive={status(x.idx, e)} onPick={() => setSel({ idx: x.idx, role: e.role })} />
            ))}
            {x.idx > 0 && x.entries.length === 1 && <span className="rp-card rp-none">{x.entries[0].role === 'critic' ? 'Surrogate unavailable (no trained model)' : 'Critic had no untried change'}</span>}
          </li>
        ))}
        {running && !final && <li className="rp-row pending"><span className="rp-n">…</span><span className="rp-card rp-none">Surrogate and critic are proposing the next change…</span></li>}
      </ol>
      {final && (
        <p className="fine">
          {STOP_TEXT[final.stop_reason ?? ''] ?? ''}. Scores are fast-simulator means over {header.seeds.length} terrain seeds (finishers score above 0.5);
          the 3D view replays a MuJoCo drive of each CAD-built design over one window of seed {header.seed}.
          {header.model_notes.length > 0 && <> Models: {header.model_notes.join('; ')}.</>}
        </p>
      )}
    </div>
  )
}
