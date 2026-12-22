import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import type { PlayEvent, PlaySeed, Track } from '../runs'
import { MODE_CODE } from '../format'
import { clock, type Trace } from '../playback'

/* The mission strip: the whole route at one scale. Lanes from the top: terrain classes (one row
 * each), events, the elevation profile (big rocks, science stops, the MuJoCo window, the route
 * inked to where the rover is and ending in a stop-bar on a failure), then battery charge.
 * `domain` zooms it (the follow view of seeds without a MuJoCo drive). */

export const CLASS_ORDER = ['rock_field', 'soft_sand', 'ripples', 'steep_slope', 'cross_slope', 'crater_rim', 'shadow', 'ice']

interface Props {
  track: Track
  play: PlaySeed
  tr: Trace
  /** current rover chainage and charge */
  x: number
  soc: number
  ghost?: { tr: Trace; x: number; label: string } | null
  window?: { w0: number; w1: number } | null
  ended: boolean
  onSeekX?: (x: number) => void
  onEvent?: (e: PlayEvent) => void
  terrainLabel: (c: string) => string
  solH?: number
  /** zoomed follow view: [from, to] m, no lanes or battery */
  domain?: [number, number]
  className?: string
}

const BAND_H = 5, EV_H = 16, PROF_H = 96, SOC_H = 42, GAP = 6

export default function MissionStrip({ track, play, tr, x, soc, ghost, window: win, ended, onSeekX, onEvent, terrainLabel, solH, domain, className }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(300)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const el = host.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(Math.max(el.clientWidth, 200)))
    ro.observe(el)
    setW(Math.max(el.clientWidth, 200))
    return () => ro.disconnect()
  }, [])

  const zoom = !!domain
  const L = Math.max(track.length_m, 1)
  const [d0, d1] = domain ?? [0, L]
  const lanes = useMemo(() => CLASS_ORDER.filter((c) => track.bands[c]?.length), [track])
  const padL = zoom ? 0 : 8, padR = zoom ? 0 : 8
  const bandsH = zoom ? 0 : lanes.length * BAND_H
  const evTop = bandsH + (lanes.length && !zoom ? GAP : 0)
  const profTop = zoom ? 6 : evTop + EV_H
  const profH = zoom ? 150 : PROF_H
  const socTop = profTop + profH + GAP
  const H = zoom ? profTop + profH + 4 : socTop + SOC_H + 14
  const X = (v: number) => padL + ((v - d0) / Math.max(d1 - d0, 1e-6)) * (w - padL - padR)
  const xs = track.x_m, zs = track.elevation_m

  const geo = useMemo(() => {
    const inD = (v: number) => v >= d0 - (d1 - d0) * 0.05 && v <= d1 + (d1 - d0) * 0.05
    const idx = xs.map((_, i) => i).filter((i) => inD(xs[i]) || (i + 1 < xs.length && inD(xs[i + 1])) || (i > 0 && inD(xs[i - 1])))
    const zz = idx.map((i) => zs[i])
    const lo = Math.min(...zz), hi = Math.max(...zz)
    const span = Math.max(hi - lo, zoom ? 2 : 1)
    const Y = (z: number) => profTop + profH - 6 - ((z - lo) / span) * (profH - (zoom ? 40 : 18))
    const zAt = (v: number) => {
      let k = 0
      while (k < xs.length - 2 && xs[k + 1] < v) k++
      const f = (v - xs[k]) / (xs[k + 1] - xs[k] || 1)
      return zs[k] + (zs[k + 1] - zs[k]) * Math.max(0, Math.min(1, f))
    }
    const line = idx.map((i, j) => `${j ? 'L' : 'M'}${X(xs[i]).toFixed(1)},${Y(zs[i]).toFixed(1)}`).join('')
    return { Y, zAt, line, idx, base: profTop + profH }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track, w, d0, d1, profTop, profH, zoom])

  const sy = (s: number) => socTop + SOC_H - s * SOC_H
  const socPath = (t: Trace) => {
    let out = '', last = -1
    t.X.forEach((v, i) => {
      const px = X(v)
      if (i && Math.abs(px - last) < 0.4 && i < t.X.length - 1) return
      out += `${out ? 'L' : 'M'}${px.toFixed(1)},${sy(t.S[i]).toFixed(1)}`
      last = px
    })
    return out
  }
  const socD = useMemo(() => (zoom ? '' : socPath(tr)), [tr, w, zoom]) // eslint-disable-line react-hooks/exhaustive-deps
  const ghostD = useMemo(() => (zoom || !ghost ? '' : socPath(ghost.tr)), [ghost?.tr, w, zoom]) // eslint-disable-line react-hooks/exhaustive-deps

  // the route inked to the rover's position
  const inked = useMemo(() => {
    const pts = geo.idx.filter((i) => xs[i] <= x).map((i) => `${X(xs[i]).toFixed(1)},${geo.Y(zs[i]).toFixed(1)}`)
    pts.push(`${X(x).toFixed(1)},${geo.Y(geo.zAt(x)).toFixed(1)}`)
    return `M${pts.join('L')}`
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [geo, x, w])

  const fail = play.fail
  const failed = !!fail
  const visible = (v: number) => v >= d0 && v <= d1
  const rx = X(x), ry = geo.Y(geo.zAt(x))
  const classesAt = (v: number) => lanes.filter((c) => track.bands[c].some(([a, b]) => v >= a && v < b))
  const reachT = (v: number) => {
    const k = tr.X.findIndex((p) => p >= v)
    return k < 0 ? null : tr.T[k]
  }
  const socAt = (v: number) => {
    const k = tr.X.findIndex((p) => p >= v)
    return k < 0 ? null : tr.S[k]
  }

  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    if (zoom) return
    const r = e.currentTarget.getBoundingClientRect()
    const v = d0 + ((e.clientX - r.left - padL) / Math.max(r.width - padL - padR, 1)) * (d1 - d0)
    setHover(Math.max(d0, Math.min(d1, v)))
  }
  const evKey = (ev: PlayEvent) => (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onEvent?.(ev) }
  }
  const evIcon = (ev: PlayEvent, cx: number, cy: number) => {
    if (ev.k === 'fail') return <path d={`M${cx - 5},${cy - 5}L${cx + 5},${cy + 5}M${cx + 5},${cy - 5}L${cx - 5},${cy + 5}`} className="ms-ev-x" />
    if (ev.k === 'finish') return <path d={`M${cx - 1},${cy + 6}V${cy - 6}L${cx + 7},${cy - 3}L${cx - 1},${cy}`} className="ms-ev-flag" />
    if (ev.k === 'stop') return <rect x={cx - 3.5} y={cy - 3.5} width={7} height={7} className="ms-ev-stop" />
    if (ev.k === 'close') return <path d={`M${cx},${cy - 5}L${cx + 5},${cy + 4}L${cx - 5},${cy + 4}Z`} className="ms-ev-close" />
    return <circle cx={cx} cy={cy} r={3.5} className="ms-ev-start" />
  }
  const hv = hover
  const tipLeft = hv === null ? 0 : Math.max(0, Math.min(w - 220, X(hv) - 110))

  return (
    <div className={`ms${zoom ? ' ms-zoom' : ''}${className ? ` ${className}` : ''}`} ref={host}>
      <svg
        width={w}
        height={H}
        viewBox={`0 0 ${w} ${H}`}
        className="ms-svg"
        role={zoom ? 'img' : 'group'}
        aria-label={zoom ? `Close-up of the route around ${Math.round(x)} m` : `Mission strip: ${Math.round(track.length_m)} m route, rover at ${Math.round(x)} m`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
        onClick={() => { if (hv !== null && onSeekX) onSeekX(hv) }}
      >
        {!zoom && lanes.map((c, i) => (
          <g key={c} className={`ms-band t-${c}`}>
            <title>{terrainLabel(c)}</title>
            {track.bands[c].map(([a, b], j) => (
              <rect key={j} x={X(a)} y={i * BAND_H} width={Math.max(X(b) - X(a), 1)} height={BAND_H - 1} />
            ))}
          </g>
        ))}
        {win && (
          <g className="ms-win">
            <rect x={X(win.w0)} y={zoom ? 0 : evTop} width={Math.max(X(win.w1) - X(win.w0), 3)} height={(zoom ? H : profTop + profH - evTop)} />
            {!zoom && (() => {
              const mid = X(win.w0) + (X(win.w1) - X(win.w0)) / 2
              const anchor = mid > w - 40 ? 'end' : mid < 40 ? 'start' : 'middle'
              return <text x={anchor === 'end' ? X(win.w0) - 3 : anchor === 'start' ? X(win.w1) + 3 : mid} y={profTop + profH - 4} textAnchor={anchor} className="ms-win-t">MuJoCo</text>
            })()}
          </g>
        )}
        <path className="ms-ground" d={`${geo.line}L${X(xs[geo.idx[geo.idx.length - 1]] ?? d1)},${geo.base}L${X(xs[geo.idx[0]] ?? d0)},${geo.base}Z`} />
        <path className="ms-route" d={geo.line} />
        {track.rocks.filter(([rx_]) => visible(rx_)).map(([rx_, size], i) => {
          const px = X(rx_), py = geo.Y(geo.zAt(rx_))
          const s = zoom ? Math.max(3, Math.min(16, size * 30)) : Math.max(2, Math.min(6, size * 8))
          return <path key={i} className="ms-rock" d={`M${px - s},${py}L${px},${py - s * 1.1}L${px + s},${py}Z`}><title>{`Rock ${size.toFixed(2)} m at ${Math.round(rx_)} m`}</title></path>
        })}
        <path className={`ms-inked${failed && ended ? ' bad' : ''}`} d={inked} />
        {failed && ended && visible(fail!.x_m) && (
          <line className="ms-stopbar" x1={X(fail!.x_m)} x2={X(fail!.x_m)} y1={geo.Y(geo.zAt(fail!.x_m)) - 14} y2={geo.Y(geo.zAt(fail!.x_m)) + 8} />
        )}
        {!zoom && play.events.filter((ev) => visible(ev.x)).map((ev, i) => {
          const cx = X(ev.x), cy = evTop + EV_H / 2
          const label = `${ev.label} at ${Math.round(ev.x)} m, ${clock(ev.t, solH)}`
          return (
            <g key={i} className={`ms-ev k-${ev.k}`} role="button" tabIndex={0} aria-label={`Jump to: ${label}`} onClick={(e) => { e.stopPropagation(); onEvent?.(ev) }} onKeyDown={evKey(ev)}>
              <title>{label}</title>
              <rect x={cx - 8} y={evTop} width={16} height={EV_H} className="ms-ev-hit" />
              {evIcon(ev, cx, cy)}
            </g>
          )
        })}
        {!zoom && (
          <g className="ms-soc">
            <line x1={padL} x2={w - padR} y1={sy(0)} y2={sy(0)} className="ms-axis" />
            <line x1={padL} x2={w - padR} y1={sy(0.25)} y2={sy(0.25)} className="ms-reserve" />
            <text x={padL + 2} y={sy(0) - 3} className="ms-lab">battery</text>
            <text x={w - padR} y={sy(0.25) - 2} textAnchor="end" className="ms-lab">25% reserve</text>
            {ghostD && <path d={ghostD} className="ms-soc-ghost" />}
            <path d={socD} className="ms-soc-line" />
            <text x={padL} y={H - 2} className="ms-lab">0 m</text>
            <text x={w - padR} y={H - 2} textAnchor="end" className="ms-lab">{Math.round(track.length_m).toLocaleString()} m</text>
          </g>
        )}
        {ghost && visible(ghost.x) && (
          <g className="ms-ghost">
            <line x1={X(ghost.x)} x2={X(ghost.x)} y1={zoom ? 0 : evTop} y2={zoom ? H : socTop + SOC_H} />
            <circle cx={X(ghost.x)} cy={geo.Y(geo.zAt(ghost.x))} r={zoom ? 6 : 4.5} />
          </g>
        )}
        <g className="ms-marker">
          <line x1={rx} x2={rx} y1={zoom ? 0 : evTop} y2={zoom ? H : socTop + SOC_H} />
          {zoom ? (
            <g transform={`translate(${rx},${ry})`} className="ms-rover">
              <rect x={-16} y={-22} width={32} height={10} rx={2} />
              <circle cx={-12} cy={-5} r={5} /><circle cx={0} cy={-5} r={5} /><circle cx={12} cy={-5} r={5} />
            </g>
          ) : (
            <>
              <circle cx={rx} cy={ry} r={5.5} className="ms-dot" />
              <circle cx={rx} cy={sy(soc)} r={3.5} className="ms-dot-soc" />
            </>
          )}
        </g>
        {hv !== null && <line className="ms-hover" x1={X(hv)} x2={X(hv)} y1={evTop} y2={socTop + SOC_H} />}
      </svg>
      {hv !== null && !zoom && (
        <div className="ms-tip" style={{ left: tipLeft }} role="tooltip">
          <b>{Math.round(hv).toLocaleString()} m</b> · {geo.zAt(hv).toFixed(1)} m elevation
          <br />
          {(classesAt(hv).map(terrainLabel).join(', ') || 'Open ground')}
          <br />
          {reachT(hv) !== null && hv <= play.distance_m
            ? <>reached {clock(reachT(hv)!, solH)} · battery {Math.round((socAt(hv) ?? 0) * 100)}%</>
            : <span className="bad">not reached{fail ? ` (${MODE_CODE[fail.mode]} at ${Math.round(fail.x_m)} m)` : ''}</span>}
          {onSeekX && reachT(hv) !== null && hv <= play.distance_m && <><br /><span className="muted">click to jump here</span></>}
        </div>
      )}
    </div>
  )
}
