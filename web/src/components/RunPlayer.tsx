import { useEffect, useMemo, useState, type KeyboardEvent } from 'react'
import type { StudioDrive, StudioStep } from '../types'
import { MODE_LABEL, partName, SLOT_LABEL } from '../format'
import { changesOf, getDrive, getSchematic, ROLE_LABEL, STOP_TEXT, type Role, type RunEntry, type RunFinal, type RunHeader, type RunIteration, type Schematic } from '../runs'
import { effHours, playsOf } from '../playback'
import Playthrough, { type NextFix } from './Playthrough'

/* One mission run: iteration 0 is a random design; each later iteration pits the surrogate's
 * proposed change against the critic's, both simulated; the better is kept if it improves.
 * The player replays the selected design over the whole route (fast simulator), with the
 * MuJoCo drive of the route's hardest window in sync, and explains where and why it failed. */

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

type Sel = { idx: number; role: Role }
const findEntry = (its: RunIteration[], s: Sel) => its.find((x) => x.idx === s.idx)?.entries.find((e) => e.role === s.role) ?? null

/** The design a run lands on: the best kept design (latest entry with the best hash), else the last kept one. */
function defaultSel(its: RunIteration[], final: RunFinal | null): Sel {
  const kept = its.flatMap((x) => x.entries.filter((e) => e.kept || x.idx === 0).map((e) => ({ idx: x.idx, role: e.role, e })))
  const best = final?.best_design_hash ? [...kept].reverse().find((k) => k.e.hash === final.best_design_hash) : null
  const pick = best ?? kept[kept.length - 1]
  return pick ? { idx: pick.idx, role: pick.role } : { idx: 0, role: 'start' }
}

/** The design that was current when round `idx` proposed (what a proposal is compared with). */
function previousCurrent(its: RunIteration[], idx: number): { idx: number; e: RunEntry } | null {
  for (const x of [...its].filter((x) => x.idx < idx).sort((a, b) => b.idx - a.idx)) {
    const e = x.entries.find((y) => y.kept || x.idx === 0)
    if (e) return { idx: x.idx, e }
  }
  return null
}

const changesText = (e: RunEntry) => changeShort(e).map((c) => `${c.slot} ${changeText(c)}`).join(', ')

/** What the iteration after this design changed, and whether that fixed it. */
function nextFix(its: RunIteration[], s: Sel, e: RunEntry): NextFix | 'final' | 'discarded' {
  if (s.idx > 0 && !e.kept) return 'discarded'
  const nx = its.find((x) => x.idx === s.idx + 1)
  if (!nx || !nx.entries.length) return 'final'
  const k = nx.entries.find((y) => y.kept) ?? nx.entries.find((y) => y.won) ?? nx.entries[0]
  const before = e.sim
  const after = k.sim
  const outcome = after.robust_success
    ? `Now finishes every seed (score ${before.score.toFixed(2)} → ${after.score.toFixed(2)})`
    : after.mode === before.mode
      ? `Still ${MODE_LABEL[after.mode].toLowerCase()}, at ${Math.round(after.distance_m)} m (score ${before.score.toFixed(2)} → ${after.score.toFixed(2)})`
      : `Now ${MODE_LABEL[after.mode].toLowerCase()} at ${Math.round(after.distance_m)} m instead (score ${before.score.toFixed(2)} → ${after.score.toFixed(2)})`
  return { idx: nx.idx, role: k.role, roleLabel: ROLE_LABEL[k.role].toLowerCase(), changes: changesText(k), outcome, ok: after.robust_success, kept: !!k.kept }
}

function SchematicView({ runId, sel, entry, live }: { runId: string | null; sel: Sel; entry: RunEntry; live: boolean }) {
  const [sv, setSv] = useState<Schematic | null>(null)
  const [view, setView] = useState<'side' | 'top'>('side')
  const [err, setErr] = useState(false)
  useEffect(() => {
    let ok = true
    setErr(false)
    getSchematic(runId, sel.idx, sel.role, entry.hash, live).then((x) => ok && setSv(x)).catch(() => ok && setErr(true))
    return () => { ok = false }
  }, [runId, sel.idx, sel.role, entry.hash, live])
  const cur = sv?.hash === entry.hash ? sv : null
  const v = view === 'top' && cur?.top ? 'top' : 'side'
  return (
    <figure className="rp-schem">
      <figcaption>
        <span className="pt-lab">Schematic</span>
        {cur?.top && (
          <span className="rp-schem-tabs" role="group" aria-label="Schematic view">
            <button type="button" className={v === 'side' ? 'on' : ''} aria-pressed={v === 'side'} onClick={() => setView('side')}>Side</button>
            <button type="button" className={v === 'top' ? 'on' : ''} aria-pressed={v === 'top'} onClick={() => setView('top')}>Top</button>
          </span>
        )}
        <span className="code muted">{entry.hash.slice(0, 8)} · {entry.mass_kg.toFixed(0)} kg</span>
      </figcaption>
      {cur ? <div className="rp-schem-svg" dangerouslySetInnerHTML={{ __html: cur[v] ?? cur.side }} /> : <div className="rp-schem-svg ph">{err ? 'No schematic exported for this design.' : 'Drawing…'}</div>}
    </figure>
  )
}

export default function RunPlayer({ runId, header, iterations, final, liveDrives, running, live, terrainLabel }: Props) {
  const [sel, setSel] = useState<Sel | null>(null)
  const [pinned, setPinned] = useState(false)
  const [fetched, setFetched] = useState<Record<string, StudioDrive>>({})
  const [driveErr, setDriveErr] = useState<string | null>(null)
  const [speed, setSpeed] = useState(8)
  const [seed, setSeed] = useState<number | null>(null)
  const [compare, setCompare] = useState(false)

  // land on the best design; while a live run is still searching, stay on the random start (re-mounting
  // the 3D view per streamed iteration would stall the page) until the viewer picks a design
  const auto: Sel = final || !running ? defaultSel(iterations, final) : { idx: 0, role: 'start' }
  const cur = pinned && sel && findEntry(iterations, sel) ? sel : auto
  const it = iterations.find((x) => x.idx === cur.idx) ?? iterations[0]
  const entry = it ? findEntry(iterations, cur) ?? it.entries[0] : null
  const k = it && entry ? key(it.idx, entry.role) : ''
  const drive = liveDrives[k] ?? fetched[k] ?? null
  const seq = useMemo(() => iterations.flatMap((x) => x.entries.map((e) => ({ idx: x.idx, role: e.role }))), [iterations])
  const pos = seq.findIndex((s) => key(s.idx, s.role) === k)

  const pick = (s: Sel) => { setPinned(true); setSel(s); setSeed(null) }

  useEffect(() => {
    setDriveErr(null)
    if (!runId || !it || !entry || liveDrives[k] || fetched[k] || !entry.has_drive) return
    let ok = true
    getDrive(runId, it.idx, entry.role, live)
      .then((d) => ok && setFetched((f) => ({ ...f, [k]: d })))
      .catch((e: Error) => ok && setDriveErr(e.message))
    return () => { ok = false }
  }, [runId, it, entry, k, liveDrives, fetched, live])

  const bestEntry = findEntry(iterations, auto)
  const plays = entry ? playsOf(entry, header) : []
  // default seed: the recorded-drive seed, unless the design fails only on another seed
  const failSeed = entry && !entry.sim.robust_success ? (plays.find((p) => p.seed === header.seed && p.mode !== 'SUCCESS') ? header.seed : entry.sim.fail_seed) : null
  const showSeed = seed !== null && plays.some((p) => p.seed === seed) ? seed : failSeed ?? header.seed
  const refEff = useMemo(() => {
    const bp = bestEntry ? playsOf(bestEntry, header).find((p) => p.seed === showSeed) : null
    return bp ? Math.max(effHours(bp), 0.5) : 1
  }, [bestEntry, header, showSeed])

  if (!it || !entry) return <p className="loading" aria-live="polite">Simulating the random start…</p>
  const step = { ...entry, index: it.idx } as unknown as StudioStep
  const cs = changeShort(entry)
  const rounds = iterations.filter((x) => x.idx > 0)
  const sw = rounds.filter((x) => x.winner === 'surrogate').length, cw = rounds.filter((x) => x.winner === 'critic').length
  const start = iterations[0]?.entries[0]
  const best = final?.best_score ?? Math.max(...iterations.map((x) => x.current_score ?? 0))
  const all = iterations.flatMap((x) => x.entries.map((e) => ({ idx: x.idx, e })))
  const recorded = all.filter(({ idx, e }) => liveDrives[key(idx, e.role)] || e.has_drive).length
  const remaining = all.length - recorded
  const statusText = running
    ? final
      ? `Search ${final.stop_reason === 'converged' ? 'converged' : 'finished'}; recording ${remaining} remaining drive${remaining === 1 ? '' : 's'}…`
      : 'Running'
    : final?.stop_reason ? STOP_TEXT[final.stop_reason] ?? final.stop_reason : '–'
  const drivePending = drive ? null : driveErr ? null : entry.has_drive ? 'Loading the MuJoCo drive…' : null
  const prev = it.idx > 0 ? previousCurrent(iterations, it.idx) : null
  const isBest = key(auto.idx, auto.role) === k
  const st = (idx: number, e: RunEntry): 'ready' | 'pending' | 'none' => (liveDrives[key(idx, e.role)] || fetched[key(idx, e.role)] || e.has_drive ? 'ready' : running ? 'pending' : 'none')

  return (
    <div className="rp">
      <div className="rp-main">
        <div className="rp-stage">
          <div className="rp-stepper">
            <button type="button" className="btn pt-step" onClick={() => pos > 0 && pick(seq[pos - 1])} disabled={pos <= 0} aria-label="Previous design">
              <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M10 3L5 8l5 5" fill="none" stroke="currentColor" strokeWidth="1.8" /></svg>
            </button>
            <p className="rp-caption" aria-live="polite">
              <span className="rp-n">{it.idx === 0 ? 'Start' : `Iteration ${it.idx}`}</span>
              <span className={`st-badge p-${entry.role}`}>{ROLE_LABEL[entry.role]}</span>
              {isBest && <span className="rp-tag kept">{final ? 'best design' : 'current best'}</span>}
              {cs.map((c, i) => (
                <span key={`${k}-${i}`} className="rp-cap-change">{i > 0 && <span className="muted" aria-hidden="true"> · </span>}<b className="rp-slot">{c.slot}</b> <span className="muted" title={c.full}>{changeText(c)}</span></span>
              ))}
              <span className="rp-of code muted">design {pos + 1} of {seq.length}</span>
            </p>
            <button type="button" className="btn pt-step" onClick={() => pos < seq.length - 1 && pick(seq[pos + 1])} disabled={pos >= seq.length - 1} aria-label="Next design">
              <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3l5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.8" /></svg>
            </button>
          </div>
          {driveErr && <p className="fine" role="alert">MuJoCo drive not available: {driveErr}</p>}
          <Playthrough
            key={`${k}-${showSeed}`}
            header={header}
            entry={entry}
            plays={plays}
            seed={showSeed}
            onSeed={setSeed}
            drive={drive}
            drivePending={drivePending}
            ghost={prev ? { label: prev.idx === 0 ? 'the random start' : `iteration ${prev.idx}’s design`, plays: playsOf(prev.e, header) } : null}
            compare={compare}
            onCompare={setCompare}
            next={nextFix(iterations, { idx: it.idx, role: entry.role }, entry)}
            onOpen={(idx, role) => pick({ idx, role: role as Role })}
            refEff={refEff}
            speed={speed}
            onSpeed={setSpeed}
            terrainLabel={terrainLabel}
            step={step}
          />
        </div>
        <aside className="rp-side">
          <SchematicView runId={runId} sel={{ idx: it.idx, role: entry.role }} entry={entry} live={live} />
          <div className="rp-detail">
            <p className="sd-why">{entry.why}</p>
            <dl className="margins sd-nums">
              <div><dt>Predicted</dt><dd>{entry.pred ? <>{entry.pred.mean.toFixed(2)} <small>[{entry.pred.lo.toFixed(2)}–{entry.pred.hi.toFixed(2)}]</small></> : '–'}</dd></div>
              <div><dt>Simulated</dt><dd><b>{entry.sim.score.toFixed(3)}</b></dd></div>
              <div><dt>Mass</dt><dd>{entry.mass_kg.toFixed(0)} kg</dd></div>
              <div><dt>Min charge</dt><dd>{Math.round(entry.sim.energy_margin * 100)}%</dd></div>
            </dl>
          </div>
          <ScoreChart its={iterations} maxIter={header.max_iter} sel={k} onPick={(idx, role) => pick({ idx, role })} />
          <p className="rp-key fine"><i className="k-line" /> kept design <i className="k-sq" /> surrogate <i className="k-ci" /> critic · filled = round winner</p>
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
              <Card key={e.role} e={e} idx={x.idx} on={k === key(x.idx, e.role)} drive={st(x.idx, e)} onPick={() => pick({ idx: x.idx, role: e.role })} />
            ))}
            {x.idx > 0 && x.entries.length === 1 && <span className="rp-card rp-none">{x.entries[0].role === 'critic' ? 'Surrogate unavailable (no trained model)' : 'Critic had no untried change'}</span>}
          </li>
        ))}
        {running && !final && <li className="rp-row pending"><span className="rp-n">…</span><span className="rp-card rp-none">Surrogate and critic are proposing the next change…</span></li>}
      </ol>
      <p className="fine">
        {!running && final?.stop_reason && <>{STOP_TEXT[final.stop_reason] ?? final.stop_reason}. </>}
        Scores are fast-simulator means over {header.seeds.length} terrain seeds (finishers score above 0.5). The player replays the fast
        simulator over the whole route of the chosen seed; the {header.route.window.length_m} m window from {header.route.window.start_m} m
        is replayed in MuJoCo (seed {header.seed} only), from the CAD-built design.
        {header.model_notes.length > 0 && <> Models: {header.model_notes.join('; ')}.</>}
      </p>
    </div>
  )
}
