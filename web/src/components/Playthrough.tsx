import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { StudioDrive, StudioStep } from '../types'
import { MODE_LABEL, SLOT_LABEL, partName } from '../format'
import type { PlayEvent, PlaySeed, RunEntry, RunHeader } from '../runs'
import { clock, decode, driveWindow, elapsed, ghostAt, SPEEDS, Timeline, trackOf } from '../playback'
import MissionStrip, { CLASS_ORDER } from './MissionStrip'

/* Start-to-end playback of one design on one terrain seed: the mission strip with a moving rover
 * on one clock, the MuJoCo drive in sync inside its window, a failure callout where it stopped,
 * and the outcome at the end. */

const StudioDrive3D = lazy(() => import('./StudioDrive3D'))
const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

export interface NextFix {
  idx: number
  role: string
  roleLabel: string
  changes: string
  outcome: string
  ok: boolean
  kept: boolean
}

interface Props {
  header: RunHeader
  entry: RunEntry
  plays: PlaySeed[]
  seed: number
  onSeed: (s: number) => void
  drive: StudioDrive | null
  /** drive expected for this entry (loading or recording) */
  drivePending: string | null
  ghost: { label: string; plays: PlaySeed[] } | null
  compare: boolean
  onCompare: (on: boolean) => void
  next: NextFix | 'final' | 'discarded' | null
  onOpen: (idx: number, role: string) => void
  refEff: number
  speed: number
  onSpeed: (s: number) => void
  terrainLabel: (c: string) => string
  step: StudioStep
}

const pct = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${Math.round(v * 100)}%`)
const PHASE_TEXT = ['Waiting', 'Driving', 'Science stop']

export default function Playthrough(props: Props) {
  const { header, entry, plays, seed, onSeed, drive, drivePending, ghost, compare, onCompare, next, onOpen, refEff, speed, onSpeed, terrainLabel, step } = props
  const play = plays.find((p) => p.seed === seed) ?? plays[0]
  const track = trackOf(header, play.seed)
  const mainSeed = play.seed === header.seed
  const win = mainSeed && drive ? driveWindow(drive, header) : null
  const tl = useMemo(() => new Timeline(play, refEff, win), [play, refEff, win?.dur, win?.w0]) // eslint-disable-line react-hooks/exhaustive-deps
  const tr = tl.tr
  const waitDrive = mainSeed && !!drivePending && !drive
  const [p, setP] = useState(() => (reduced() ? tl.total : 0))
  const [playing, setPlaying] = useState(() => !reduced())
  const clockRef = useRef(0)
  const pRef = useRef(p)
  const lastT = useRef(0)
  const speedRef = useRef(speed)
  useEffect(() => { speedRef.current = speed }, [speed])

  // a drive that arrives later re-times the clock: keep the mission time
  const prevTl = useRef(tl)
  useEffect(() => {
    if (prevTl.current === tl) return
    prevTl.current = tl
    const np = pRef.current >= tl.total - 1e-6 ? tl.total : tl.pAt(lastT.current)
    pRef.current = np
    setP(np)
  }, [tl])

  useEffect(() => {
    if (!playing || waitDrive) return
    // the 3D view reads the clock every frame; the strip and readouts re-render at ~30 fps
    let raf = 0, last = performance.now(), shown = 0
    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.1)
      last = now
      const np = Math.min(pRef.current + dt * speedRef.current, tl.total)
      pRef.current = np
      clockRef.current = tl.at(np).driveT
      if (np >= tl.total) { setP(np); setPlaying(false); return }
      if (now - shown > 33) { shown = now; setP(np) }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, tl, waitDrive])

  const st = tl.at(p)
  useLayoutEffect(() => {
    clockRef.current = st.driveT
    lastT.current = st.t
  })
  const ended = p >= tl.total - 1e-6
  const seekP = useCallback((np: number) => {
    const v = Math.max(0, Math.min(tl.total, np))
    pRef.current = v
    setP(v)
  }, [tl])
  const toggle = () => {
    if (!playing && pRef.current >= tl.total - 1e-6) seekP(0)
    setPlaying(!playing)
  }
  const jumpEvent = (ev: PlayEvent) => {
    seekP(ev.k === 'fail' || ev.k === 'finish' ? tl.total : tl.pAt(ev.t))
    if (ev.k === 'fail' || ev.k === 'finish') setPlaying(false)
  }
  const seekX = (x: number) => {
    if (x > play.distance_m) return
    seekP(tl.pAt(tl.tAtX(x)))
  }
  const evs = play.events
  const evIdx = evs.findIndex((e) => tl.pAt(e.t) > p + 0.05)
  const prevEv = () => {
    const before = evs.filter((e) => tl.pAt(e.t) < p - 0.3)
    if (before.length) jumpEvent(before[before.length - 1])
  }
  const nextEv = () => { if (evIdx >= 0) jumpEvent(evs[evIdx]) }

  const gPlay = compare && ghost ? ghost.plays.find((g) => g.seed === play.seed) ?? null : null
  const gTr = useMemo(() => (gPlay ? decode(gPlay) : null), [gPlay])
  const g = gTr ? ghostAt(gTr, st.t) : null

  const classes = CLASS_ORDER.filter((c) => track.bands[c]?.some(([a, b]) => st.x >= a && st.x < b))
  const fail = play.fail
  const inWin = st.phase === 'mujoco'
  const block = tl.block()
  const w0 = header.route.window.start_m, w1 = w0 + header.route.window.length_m
  const failLocal = fail && mainSeed && fail.x_m >= w0 && fail.x_m <= w1 ? fail.x_m - w0 : null
  const mjVerdict = drive?.result
  const mjPass = mjVerdict?.outcome === 'pass'
  const fastPassWin = play.distance_m >= w1
  const differs = mainSeed && drive && tl.reachesWindow && mjPass !== fastPassWin
  const mjWords: Record<string, string> = { pass: 'finished the window', stall: 'stalled', tip: 'tipped over', high_centre: 'high-centred' }

  const seedOk = (s: PlaySeed) => s.mode === 'SUCCESS'
  const callAt = fail ? Math.max(4, Math.min(96, (fail.x_m / Math.max(track.length_m, 1)) * 100)) : 50
  const solH = header.sol_h

  const view = mainSeed && (drive || waitDrive || drivePending) ? (
    drive ? (
      <div className="pt-3d">
        <Suspense fallback={<div className="sd3-ph">Loading 3D view…</div>}>
          <StudioDrive3D drive={drive} geometry={entry.geometry} route={header.route} step={step} autoplay={false} speed={speed} onSpeed={onSpeed} clockRef={clockRef} failX={failLocal} />
        </Suspense>
        <p className={`pt-badge${inWin ? ' on' : ''}`} aria-live="polite">
          {inWin
            ? <>MuJoCo physics · {Math.round(w0)}–{Math.round(w1)} m · {(st.driveT).toFixed(0)} / {(block ? block[1] - block[0] : 0).toFixed(0)} s</>
            : tl.reachesWindow
              ? st.x < w0
                ? <>Fast simulator at {Math.round(st.x)} m · MuJoCo window at {Math.round(w0)}–{Math.round(w1)} m</>
                : <>Fast simulator at {Math.round(st.x)} m · MuJoCo window done ({mjWords[mjVerdict?.outcome ?? ''] ?? mjVerdict?.outcome})</>
              : <>Fast simulator · never reached the MuJoCo window ({Math.round(w0)}–{Math.round(w1)} m); stopped at {Math.round(play.distance_m)} m</>}
        </p>
      </div>
    ) : (
      <div className="sd3-ph pt-wait" role="status">{drivePending}</div>
    )
  ) : (
    <div className="pt-follow">
      <MissionStrip track={track} play={play} tr={tr} x={st.x} soc={st.soc} ghost={g && gTr ? { tr: gTr, x: g.x, label: ghost!.label } : null} ended={ended} terrainLabel={terrainLabel} solH={solH} domain={[st.x - 70, st.x + 70]} window={mainSeed ? { w0, w1 } : null} />
      <p className="pt-badge">
        Fast simulator, seed {play.seed} · close-up of {Math.round(Math.max(st.x - 70, 0))}–{Math.round(st.x + 70)} m
        {mainSeed ? '' : ` · the MuJoCo drive was recorded on seed ${header.seed} only`}
      </p>
    </div>
  )

  return (
    <div className="pt">
      {view}

      <div className="pt-seeds" role="radiogroup" aria-label="Terrain seed">
        <span className="pt-lab">Terrain seed</span>
        {plays.map((s) => (
          <button key={s.seed} type="button" role="radio" aria-checked={s.seed === play.seed} className={`pt-seed${s.seed === play.seed ? ' on' : ''}${seedOk(s) ? '' : ' bad'}`} onClick={() => onSeed(s.seed)}>
            <span className="code">{s.seed}</span>
            <span className={`mode m-${s.mode}`}>{s.mode === 'SUCCESS' ? 'finishes' : MODE_LABEL[s.mode]}</span>
            {s.seed === header.seed && <small>3D</small>}
          </button>
        ))}
        {ghost && (
          <label className="check pt-compare">
            <input type="checkbox" checked={compare} onChange={(e) => onCompare(e.target.checked)} /> Compare with {ghost.label}
          </label>
        )}
      </div>

      <MissionStrip
        track={track}
        play={play}
        tr={tr}
        x={st.x}
        soc={st.soc}
        ghost={g && gTr ? { tr: gTr, x: g.x, label: ghost!.label } : null}
        window={mainSeed ? { w0, w1 } : null}
        ended={ended}
        onSeekX={seekX}
        onEvent={jumpEvent}
        terrainLabel={terrainLabel}
        solH={solH}
      />
      <ul className="pt-legend" aria-label="Strip legend">
        {CLASS_ORDER.filter((c) => track.bands[c]?.length).map((c) => <li key={c}><i className={`lg-band t-${c}`} />{terrainLabel(c)}</li>)}
        <li><i className="lg-ink" />route driven</li>
        {mainSeed && <li><i className="lg-win" />MuJoCo window</li>}
        <li><i className="lg-soc" />battery</li>
        {g && <li><i className="lg-ghost" />{ghost!.label}</li>}
      </ul>

      <div className="pt-controls">
        <button type="button" className="btn pt-play" onClick={toggle} aria-label={playing ? 'Pause' : ended ? 'Replay' : 'Play'} disabled={waitDrive}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            {playing ? <path d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor" /> : <path d="M4 2.5v11l9-5.5z" fill="currentColor" />}
          </svg>
          {playing ? 'Pause' : ended ? 'Replay' : 'Play'}
        </button>
        <button type="button" className="btn pt-step" onClick={prevEv} aria-label="Previous event">
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M3 3h2v10H3zM13 3v10L6 8z" fill="currentColor" /></svg>
        </button>
        <button type="button" className="btn pt-step" onClick={nextEv} aria-label="Next event" disabled={evIdx < 0}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M11 3h2v10h-2zM3 3v10l7-5z" fill="currentColor" /></svg>
        </button>
        <input type="range" min={0} max={tl.total} step={0.01} value={p} aria-label="Scrub the traverse" aria-valuetext={`${Math.round(st.x)} m, ${clock(st.t, solH)}`} onChange={(e) => { seekP(Number(e.target.value)); }} />
        <label className="sd3-speed">
          <span className="visually-hidden">Playback speed</span>
          <select value={speed} onChange={(e) => onSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
          </select>
        </label>
      </div>

      {ended && fail ? (
        <section className="pt-callout" style={{ ['--at' as string]: `${callAt}%` }} aria-labelledby="pt-c-h" role="status">
          <h3 id="pt-c-h"><span className={`mode m-${fail.mode}`}>{MODE_LABEL[fail.mode]}</span> {fail.what}</h3>
          <p className="pt-c-when">
            At <b>{Math.round(fail.x_m).toLocaleString()} m</b> of {Math.round(track.length_m).toLocaleString()} m ({Math.round((fail.x_m / Math.max(track.length_m, 1)) * 100)}%),
            {' '}{clock(fail.t_h, solH)} · {fail.classes.map(terrainLabel).join(', ') || 'open ground'} · seed {play.seed}
          </p>
          {fail.why.length > 0 && (
            <dl className="pt-c-why">
              {fail.why.map((w, i) => (
                <div key={i} className={w.bad ? 'bad' : undefined}>
                  <dt>{w.label}</dt>
                  <dd>{w.text}</dd>
                </div>
              ))}
            </dl>
          )}
          {fail.parts.length > 0 && (
            <p className="pt-c-part"><span className="pt-lab">Responsible</span> {fail.parts.map((x) => `${SLOT_LABEL[x.slot] ?? x.slot} (${partName(x.name)})`).join(', ')}</p>
          )}
          {failLocal !== null && drive && (
            <p className="pt-c-mj"><span className="pt-lab">MuJoCo</span> inside the drive window; MuJoCo’s own run {mjWords[drive.result.outcome] ?? drive.result.outcome} at {drive.result.distance_m.toFixed(1)} m of {drive.result.section_m} m{mjPass ? ' (it disagrees with the fast simulator here)' : ''}.</p>
          )}
          <NextLine next={next} onOpen={onOpen} />
        </section>
      ) : ended ? (
        <dl className="pt-out" aria-label="Outcome">
          <div className="k ok"><dt>Outcome</dt><dd>Finished seed {play.seed}</dd></div>
          <div><dt>Distance</dt><dd>{Math.round(play.distance_m).toLocaleString()} m</dd></div>
          <div><dt>Time</dt><dd>{elapsed(play.time_h, solH)}</dd></div>
          {play.out && <div><dt>Energy used</dt><dd>{(play.out.energy_wh ?? 0).toLocaleString()} Wh</dd></div>}
          {play.out && <div><dt>Min charge</dt><dd>{pct(play.out.min_soc)}</dd></div>}
          {play.out && <div><dt>Tip margin</dt><dd>{play.out.tip_deg?.toFixed(1)}°</dd></div>}
          {play.out && <div><dt>Science stops</dt><dd>{play.out.stops} / {play.out.n_stops}</dd></div>}
          <div><dt>Score</dt><dd><b>{play.score.toFixed(3)}</b></dd></div>
        </dl>
      ) : (
        <dl className="pt-out live" aria-label="Rover now">
          <div className="k"><dt>Mission clock</dt><dd>{clock(st.t, solH)}</dd></div>
          <div><dt>Distance</dt><dd>{Math.round(st.x).toLocaleString()} <small>/ {Math.round(track.length_m).toLocaleString()} m</small></dd></div>
          <div><dt>{inWin ? 'Speed (MuJoCo)' : 'Speed'}</dt><dd>{st.v === null ? PHASE_TEXT[st.act] : `${(st.v * 100).toFixed(1)} cm/s`}</dd></div>
          <div><dt>Battery</dt><dd>{pct(st.soc)}{g && <small> vs {pct(g.soc)}</small>}</dd></div>
          <div><dt>Terrain</dt><dd>{classes.map(terrainLabel).join(', ') || 'Open ground'}</dd></div>
          <div><dt>Model</dt><dd>{inWin ? 'MuJoCo' : 'Fast simulator'}</dd></div>
        </dl>
      )}
      {differs && !ended && st.x > w1 && (
        <p className="fine pt-note">MuJoCo’s 20 m drive {mjWords[mjVerdict!.outcome] ?? mjVerdict!.outcome}; the fast simulator {fastPassWin ? 'got through' : 'did not'}. The score follows the fast simulator over the whole route.</p>
      )}
    </div>
  )
}

function NextLine({ next, onOpen }: { next: Props['next']; onOpen: Props['onOpen'] }) {
  if (next === null) return null
  if (next === 'final') return <p className="pt-c-next"><span className="pt-lab">Next</span> This is the run’s last design: no later iteration tried to fix it.</p>
  if (next === 'discarded') return <p className="pt-c-next"><span className="pt-lab">Next</span> This proposal was not kept, so the next iteration started again from the design before it.</p>
  return (
    <p className="pt-c-next">
      <span className="pt-lab">Next</span> Iteration {next.idx}, {next.roleLabel}{next.kept ? '' : ' (best of the round, not kept)'}: {next.changes}. {next.outcome}.{' '}
      <button type="button" className="linkish" onClick={() => onOpen(next.idx, next.role)}>Play that design</button>
    </p>
  )
}
