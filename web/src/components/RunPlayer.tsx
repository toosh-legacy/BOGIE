import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import type { StudioDrive, StudioRoute, StudioStep } from '../types'
import { MODE_LABEL, partName, SLOT_LABEL } from '../format'
import { changesOf, getDrive, ROLE_LABEL, STOP_TEXT, type Role, type RunEntry, type RunFinal, type RunHeader, type RunIteration } from '../runs'

/* One mission run: iteration 0 is a random design; each later iteration pits the surrogate's
 * proposed change against the critic's, both simulated; the better is kept if it improves.
 * The 3D view plays each simulated design's MuJoCo drive over the same stretch of route. */

const StudioDrive3D = lazy(() => import('./StudioDrive3D'))
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const key = (idx: number, role: Role) => `${idx}-${role}`

type Short = { slot: string; to: string; from?: string; full?: string }
/** Every change of an entry, short form ("Battery", "A → B"); the random start as one pseudo-change. */
const changeShort = (e: RunEntry): Short[] => {
  const cs = changesOf(e)
  if (!cs.length) return [{ slot: 'Random start', to: `${Object.keys(e.design.parts).length} parts, seeded` }]
  return cs.map((c) =>
    c.kind === 'part'
      ? { slot: SLOT_LABEL[c.slot] ?? c.slot, to: partName(c.new_name), from: partName(c.old_name), full: `${c.old_name} → ${c.new_name}` }
      : { slot: c.name === 'drive_speed_frac' ? 'Drive speed' : 'Array tilt', to: `${c.new}`, from: `${c.old}` },
  )
}
const changeText = (c: Short) => `${c.from ? `${c.from} → ` : ''}${c.to}`
const changeTitle = (cs: Short[]) => cs.map((c) => `${c.slot}: ${c.full ?? changeText(c)}`).join(' · ')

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
  const W = 360, H = 164, padL = 38, padR = 10, padT = 18, padB = 32
  const n = Math.max(maxIter, 1)
  const X = (i: number) => padL + (i * (W - padL - padR)) / n
  const Y = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * (H - padT - padB)
  const cur = its.map((it, i) => `${i ? 'L' : 'M'}${X(it.idx).toFixed(1)},${Y(it.current_score ?? it.entries[0].sim.score).toFixed(1)}`).join('')
  return (
    <svg className="rp-chart" viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Score by iteration: kept design (line), surrogate (squares) and critic (circles) proposals">
      <text className="ch-tick" x={padL - 8} y={9} textAnchor="end">score</text>
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line className="ch-grid" x1={padL} x2={W - padR} y1={Y(v)} y2={Y(v)} />
          <text className="ch-tick" x={padL - 8} y={Y(v) + 3.5} textAnchor="end">{v.toFixed(1)}</text>
        </g>
      ))}
      {Array.from({ length: n + 1 }, (_, i) => (
        <text key={i} className="ch-tick" x={X(i)} y={H - padB + 15} textAnchor="middle">{i}</text>
      ))}
      <text className="ch-tick" x={(padL + W - padR) / 2} y={H - 3} textAnchor="middle">iteration</text>
      <path className="st-line" d={cur} />
      {its.flatMap((it) =>
        it.entries.map((e) => {
          const dx = e.role === 'surrogate' ? -4 : e.role === 'critic' ? 4 : 0
          const x = X(it.idx) + dx, y = Y(e.sim.score)
          const on = sel === key(it.idx, e.role)
          const cls = `rp-pt r-${e.role}${e.won ? ' won' : ''}${on ? ' on' : ''}`
          const label = `${it.idx === 0 ? 'Start' : `Iteration ${it.idx}`}, ${ROLE_LABEL[e.role]}, score ${e.sim.score.toFixed(3)}${e.won && it.idx > 0 ? ', round winner' : ''}`
          const onKey = (ev: KeyboardEvent) => {
            if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onPick(it.idx, e.role) }
          }
          return (
            <g key={key(it.idx, e.role)} className={cls} tabIndex={0} role="button" aria-label={label} aria-pressed={on} onClick={() => onPick(it.idx, e.role)} onKeyDown={onKey}>
              <title>{label}</title>
              {e.role === 'surrogate' ? <rect x={x - 3.5} y={y - 3.5} width={7} height={7} /> : <circle cx={x} cy={y} r={e.role === 'start' ? 4.5 : 3.8} />}
            </g>
          )
        }),
      )}
    </svg>
  )
}

function Card({ e, idx, on, onPick, drive }: { e: RunEntry; idx: number; on: boolean; onPick: () => void; drive: 'ready' | 'pending' | 'none' }) {
  const cs = changeShort(e)
  return (
    <button type="button" className={`rp-card r-${e.role}${e.won ? ' won' : ''}${e.kept ? ' kept' : ''}${on ? ' on' : ''}`} aria-pressed={on} onClick={onPick}>
      <span className="rp-card-top">
        <span className={`st-badge p-${e.role}`}>{ROLE_LABEL[e.role]}</span>
        {idx > 0 && e.kept && <span className="rp-tag kept">kept</span>}
        {idx > 0 && e.won && !e.kept && <span className="rp-tag">better, not kept</span>}
        {cs.length > 1 && <span className="rp-tag multi" title={changeTitle(cs)}>{cs.length} changes</span>}
        <span className={`rp-drive d-${drive}`} title={drive === 'ready' ? 'Animation ready' : drive === 'pending' ? 'Recording the MuJoCo drive…' : 'No drive'} aria-hidden="true" />
      </span>
      <span className="rp-change" title={changeTitle(cs)}>
        {cs.map((c, i) => <span key={i} className="rp-change-1"><b>{c.slot}</b> <span>{changeText(c)}</span></span>)}
      </span>
      <span className="rp-nums">
        {e.pred && <span title="Surrogate prediction, 90% interval">pred {e.pred.mean.toFixed(2)} <small>[{e.pred.lo.toFixed(2)}–{e.pred.hi.toFixed(2)}]</small></span>}
        <span><b>{e.sim.score.toFixed(3)}</b> <small>{e.sim.n_success}/{e.sim.per_seed.length} seeds</small></span>
      </span>
      <span className={`rp-out ${e.sim.robust_success ? 'ok' : 'bad'}`}>{outcomeText(e)}</span>
    </button>
  )
}

/** While a design's MuJoCo drive is still recording: the whole route profile with the replay
 * window marked and the fast simulator's result inked to where it stopped. */
function Pending({ route, entry, recorded, total, msg }: { route: StudioRoute; entry: RunEntry; recorded: number; total: number; msg: string }) {
  const W = 1000, H = 120, pad = 10
  const xs = route.x_m, es = route.elevation_m
  const L = Math.max(route.length_m, xs[xs.length - 1] ?? 1, 1)
  const lo = Math.min(...es), hi = Math.max(...es), span = Math.max(hi - lo, 1)
  const X = (x: number) => (x / L) * W
  const Y = (z: number) => H - pad - ((z - lo) / span) * (H - 2 * pad - 14)
  const line = xs.map((x, i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(es[i]).toFixed(1)}`).join('')
  const stop = entry.sim.robust_success ? L : Math.min(entry.sim.fail_x_m ?? entry.sim.distance_m, L)
  const done = xs.map((x, i) => [x, es[i]] as const).filter(([x]) => x <= stop)
  const inked = done.map(([x, z], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(z).toFixed(1)}`).join('')
  const w0 = X(route.window.start_m), w1 = X(route.window.start_m + route.window.length_m)
  const zs = (x: number) => {
    let k = 0
    while (k < xs.length - 1 && xs[k + 1] < x) k++
    return Y(es[k])
  }
  return (
    <div className="sd3-ph rp-pending" role="status">
      <svg className="rp-prof" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
        <rect className="rp-win" x={w0} y={0} width={Math.max(w1 - w0, 3)} height={H} />
        <path className="rp-ground" d={`${line}L${W},${H}L0,${H}Z`} />
        <path className="rp-route" d={line} />
        {inked && <path className={`rp-inked ${entry.sim.robust_success ? 'ok' : 'bad'}`} d={inked} />}
        {!entry.sim.robust_success && <line className="rp-stop" x1={X(stop)} x2={X(stop)} y1={zs(stop) - 12} y2={zs(stop) + 6} />}
      </svg>
      <div className="rp-pending-t">
        <p><b>{msg}</b></p>
        <p className="muted">
          Fast simulator: {outcomeText(entry)} · score {entry.sim.score.toFixed(3)}. The shaded band is the {route.window.length_m} m window MuJoCo replays, from {route.window.start_m} m.
        </p>
        <p className="code">MuJoCo drives recorded: {recorded} of {total}</p>
      </div>
    </div>
  )
}

export default function RunPlayer({ runId, header, iterations, final, liveDrives, running, live, terrainLabel }: Props) {
  const [sel, setSel] = useState<{ idx: number; role: Role }>({ idx: 0, role: 'start' })
  const [fetched, setFetched] = useState<Record<string, StudioDrive>>({})
  const [driveErr, setDriveErr] = useState<string | null>(null)
  const [auto, setAuto] = useState(!reduced())
  const [winnersOnly, setWinnersOnly] = useState(false)
  const [speed, setSpeed] = useState(8)
  /** the viewer picked this entry by hand: auto-advance leaves it alone */
  const [pinned, setPinned] = useState(false)
  /** auto-play reached the last entry; move on when the next iteration arrives */
  const [waiting, setWaiting] = useState<string | null>(null)
  const played = useRef(new Set<string>())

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
  const isReady = useCallback(
    (idx: number, e: RunEntry) => !!(liveDrives[key(idx, e.role)] || fetched[key(idx, e.role)] || e.has_drive),
    [liveDrives, fetched],
  )
  const status = (idx: number, e: RunEntry): 'ready' | 'pending' | 'none' => (isReady(idx, e) ? 'ready' : running ? 'pending' : 'none')
  const all = iterations.flatMap((x) => x.entries.map((e) => ({ idx: x.idx, e })))
  const recorded = all.filter(({ idx, e }) => isReady(idx, e)).length

  const pick = (s: { idx: number; role: Role }) => { setPinned(true); setWaiting(null); setSel(s) }

  useEffect(() => { if (drive) played.current.add(k) }, [drive, k])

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
    setPinned(false)
    const j = seq.findIndex((s) => s.idx === sel.idx && s.role === sel.role)
    const nx = seq[j + 1]
    if (nx) setSel(nx)
    else setWaiting(key(sel.idx, sel.role))
  }, [auto, seq, sel])

  // auto-play ran out of entries: continue as soon as the next iteration streams in
  useEffect(() => {
    if (!waiting || !auto) return
    const j = seq.findIndex((s) => key(s.idx, s.role) === waiting)
    if (j >= 0 && seq[j + 1]) { setWaiting(null); setSel(seq[j + 1]) }
  }, [waiting, auto, seq])

  // live run, this entry's MuJoCo drive is still recording: watch the next drive that is ready
  useEffect(() => {
    if (!auto || pinned || !running || !entry || drive || entry.has_drive) return
    const j = seq.findIndex((s) => s.idx === sel.idx && s.role === sel.role)
    const order = [...seq.slice(j + 1), ...seq.slice(0, Math.max(j, 0))]
    const nx = order.find((s) => {
      const e = iterations.find((x) => x.idx === s.idx)?.entries.find((y) => y.role === s.role)
      return e && isReady(s.idx, e) && !played.current.has(key(s.idx, s.role))
    })
    if (nx) { setWaiting(null); setSel(nx) }
  }, [auto, pinned, running, entry, drive, seq, sel, iterations, isReady])

  // no animation for this entry (fast-sim only): hold briefly, then move on
  useEffect(() => {
    if (!auto || !entry || drive || (running && !entry.has_drive) || entry.has_drive) return
    const t = window.setTimeout(next, 1600)
    return () => window.clearTimeout(t)
  }, [auto, entry, drive, running, next])

  if (!it || !entry) return <p className="loading" aria-live="polite">Simulating the random start…</p>
  const step = { ...entry, index: it.idx } as unknown as StudioStep
  const cs = changeShort(entry)
  const rounds = iterations.filter((x) => x.idx > 0)
  const sw = rounds.filter((x) => x.winner === 'surrogate').length, cw = rounds.filter((x) => x.winner === 'critic').length
  const start = iterations[0]?.entries[0]
  const best = final?.best_score ?? Math.max(...iterations.map((x) => x.current_score ?? 0))
  const remaining = all.length - recorded
  const statusText = running
    ? final
      ? `Search ${final.stop_reason === 'converged' ? 'converged' : 'finished'}; recording ${remaining} remaining drive${remaining === 1 ? '' : 's'}…`
      : 'Running'
    : final?.stop_reason ? STOP_TEXT[final.stop_reason] ?? final.stop_reason : '–'
  const pendingMsg = driveErr
    ? `Drive not available: ${driveErr}`
    : entry.has_drive ? 'Loading drive…' : running ? 'Recording this design’s MuJoCo drive…' : 'No MuJoCo drive recorded for this design.'

  return (
    <div className="rp">
      <div className="rp-main">
        <div className="rp-stage">
          <p className="rp-caption" aria-live="polite">
            <span className="rp-n">{it.idx === 0 ? 'Start' : `Iteration ${it.idx}`}</span>
            <span className={`st-badge p-${entry.role}`}>{ROLE_LABEL[entry.role]}</span>
            {cs.map((c, i) => (
              <span key={`${k}-${i}`} className="rp-cap-change">{i > 0 && <span className="muted" aria-hidden="true"> · </span>}<b className="rp-slot">{c.slot}</b> <span className="muted" title={c.full}>{changeText(c)}</span></span>
            ))}
            {drive && reduced() && <span className="rp-hint">Press Play to watch this drive</span>}
          </p>
          <div className="rp-view" key={k}>
            {drive ? (
              <Suspense fallback={<div className="sd3-ph">Loading 3D view…</div>}>
                <StudioDrive3D key={k} drive={drive} geometry={entry.geometry} route={header.route} step={step} autoplay={auto} speed={speed} onSpeed={setSpeed} onEnd={next} />
              </Suspense>
            ) : (
              <Pending route={header.route} entry={entry} recorded={recorded} total={all.length} msg={pendingMsg} />
            )}
          </div>
          <div className="studio-bar">
            <label className="check"><input type="checkbox" checked={auto} onChange={(e) => { setAuto(e.target.checked); setPinned(false) }} /> Auto-play each simulation</label>
            <label className="check"><input type="checkbox" checked={winnersOnly} onChange={(e) => setWinnersOnly(e.target.checked)} /> Winners only</label>
            <span className="fine">Same {header.route.window.length_m} m stretch for every design: the route’s hardest window, from {header.route.window.start_m} m.</span>
          </div>
        </div>
        <aside className="rp-side">
          <ScoreChart its={iterations} maxIter={header.max_iter} sel={k} onPick={(idx, role) => pick({ idx, role })} />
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

      <dl className="rp-summary">
        <div className="rp-s-key"><dt>Status</dt><dd>{running ? <span className="rp-live">{statusText}</span> : statusText}</dd></div>
        <div className="rp-s-x"><dt>Iterations</dt><dd>{rounds.length} <small>of {header.max_iter}</small></dd></div>
        <div className="rp-s-key"><dt>Score</dt><dd>{start?.sim.score.toFixed(3)} → <b>{best.toFixed(3)}</b></dd></div>
        <div className="rp-s-x"><dt>Rounds won</dt><dd>Surrogate {sw} · Critic {cw}</dd></div>
        <div className="rp-s-x"><dt>Seeds</dt><dd className="code">{header.seeds.join(', ')}</dd></div>
      </dl>

      <ol className="rp-iters" aria-label="Iterations">
        {iterations.map((x) => (
          <li key={x.idx} className={`rp-row${x.idx === 0 ? ' start' : ''}`}>
            <span className="rp-n">{x.idx === 0 ? '0' : x.idx}</span>
            {x.entries.map((e) => (
              <Card key={e.role} e={e} idx={x.idx} on={k === key(x.idx, e.role)} drive={status(x.idx, e)} onPick={() => pick({ idx: x.idx, role: e.role })} />
            ))}
            {x.idx > 0 && x.entries.length === 1 && <span className="rp-card rp-none">{x.entries[0].role === 'critic' ? 'Surrogate unavailable (no trained model)' : 'Critic had no untried change'}</span>}
          </li>
        ))}
        {running && !final && <li className="rp-row pending"><span className="rp-n">…</span><span className="rp-card rp-none">Surrogate and critic are proposing the next change…</span></li>}
      </ol>
      <p className="fine">
        {!running && final?.stop_reason && <>{STOP_TEXT[final.stop_reason] ?? final.stop_reason}. </>}
        Scores are fast-simulator means over {header.seeds.length} terrain seeds (finishers score above 0.5);
        the 3D view replays a MuJoCo drive of each CAD-built design over one window of seed {header.seed}.
        {header.model_notes.length > 0 && <> Models: {header.model_notes.join('; ')}.</>}
      </p>
    </div>
  )
}
