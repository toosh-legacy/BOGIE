import { useEffect, useRef } from 'react'
import type { StudioChange, StudioStep } from '../types'
import { MODE_LABEL, SLOT_LABEL } from '../format'
import { changeText, PROPOSER_LABEL } from '../studio'

/* Filmstrip of design iterations plus a score-over-iterations chart.
 * Each card: step, the change made, who proposed it, predicted vs simulated score, outcome. */

/** Short form for cards: the slot and the new part only. */
const changeShort = (c: StudioChange | null) => {
  if (!c) return { slot: 'Start', to: '' }
  if (c.kind === 'part') return { slot: SLOT_LABEL[c.slot] ?? c.slot, to: c.new_name }
  return { slot: c.name === 'drive_speed_frac' ? 'Drive speed' : 'Array tilt', to: `${c.old} → ${c.new}` }
}

function ScoreChart({ steps, active, onPick }: { steps: StudioStep[]; active: number; onPick: (i: number) => void }) {
  const W = 560, H = 150, padL = 34, padR = 12, padT = 12, padB = 24
  const n = Math.max(steps.length, 2)
  const X = (i: number) => padL + (i * (W - padL - padR)) / (n - 1)
  const Y = (v: number) => padT + (1 - v) * (H - padT - padB)
  const sim = steps.map((s, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(s.result.score).toFixed(1)}`).join('')
  return (
    <svg className="st-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Simulated score by iteration, from ${steps[0]?.result.score.toFixed(2)} to ${steps[steps.length - 1]?.result.score.toFixed(2)}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line className="ch-grid" x1={padL} x2={W - padR} y1={Y(v)} y2={Y(v)} />
          <text className="ch-tick" x={padL - 6} y={Y(v) + 3} textAnchor="end">{v.toFixed(2)}</text>
        </g>
      ))}
      <line className="ch-target" x1={padL} x2={W - padR} y1={Y(0.5)} y2={Y(0.5)} />
      <text className="ch-label" x={W - padR} y={Y(0.5) - 4} textAnchor="end">finishers score above 0.5</text>
      {steps.map((s, i) =>
        s.prediction ? (
          <g key={`p${i}`} className="st-pred">
            <line x1={X(i) - 7} x2={X(i) - 7} y1={Y(s.prediction.hi)} y2={Y(s.prediction.lo)} />
            <line x1={X(i) - 10} x2={X(i) - 4} y1={Y(s.prediction.mean)} y2={Y(s.prediction.mean)} />
          </g>
        ) : null,
      )}
      <path className="st-line" d={sim} />
      {steps.map((s, i) => (
        <g key={i} className="st-pt" onClick={() => onPick(i)}>
          <circle cx={X(i)} cy={Y(s.result.score)} r={i === active ? 6 : 4} className={s.result.mode === 'SUCCESS' ? 'ok' : 'bad'} />
          <text className="ch-tick" x={X(i)} y={H - 6} textAnchor="middle">{s.index}</text>
        </g>
      ))}
    </svg>
  )
}

export default function StudioTimeline({ steps, active, onPick, pending }: { steps: StudioStep[]; active: number; onPick: (i: number) => void; pending?: boolean }) {
  const strip = useRef<HTMLOListElement>(null)
  useEffect(() => {
    // scroll the filmstrip only (never the page) so the active card is in view
    const box = strip.current
    const el = box?.children[active] as HTMLElement | undefined
    if (!box || !el) return
    const left = el.offsetLeft - box.offsetLeft
    if (left < box.scrollLeft || left + el.offsetWidth > box.scrollLeft + box.clientWidth) {
      box.scrollTo({ left: Math.max(0, left - 8), behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
    }
  }, [active])
  return (
    <section className="st" aria-label="Design iterations">
      <div className="st-head">
        <h2>Iterations</h2>
        <p className="fine">
          Dots: simulated score. Bars: the surrogate's 90% interval, predicted before simulating.
        </p>
      </div>
      <ScoreChart steps={steps} active={active} onPick={onPick} />
      <ol className="st-strip" ref={strip}>
        {steps.map((s, i) => {
          const c = changeShort(s.change)
          const ok = s.result.mode === 'SUCCESS'
          return (
            <li key={s.index}>
              <button type="button" className={`st-card${i === active ? ' on' : ''}`} aria-current={i === active ? 'step' : undefined} onClick={() => onPick(i)}>
                <span className="st-row">
                  <span className="st-n">{s.index}</span>
                  {s.proposer ? <span className={`st-badge p-${s.proposer}`}>{PROPOSER_LABEL[s.proposer]}</span> : <span className="st-badge">Start</span>}
                </span>
                {s.side_svg ? <span className="st-thumb" aria-hidden="true" dangerouslySetInnerHTML={{ __html: s.side_svg }} /> : null}
                <span className="st-change">
                  <b>{c.slot}</b>
                  {c.to && <span title={changeText(s.change)}>{c.to}</span>}
                </span>
                <span className="st-scores">
                  {s.prediction && <span className="muted">pred {s.prediction.mean.toFixed(2)}</span>}
                  <span>sim <b>{s.result.score.toFixed(2)}</b></span>
                </span>
                <span className={`mode m-${s.result.mode}`}>{ok ? 'Completed' : `${MODE_LABEL[s.result.mode]} · ${Math.round(s.result.distance_m)} m`}</span>
              </button>
            </li>
          )
        })}
        {pending && (
          <li>
            <div className="st-card st-pending" aria-live="polite">Simulating next change…</div>
          </li>
        )}
      </ol>
    </section>
  )
}
