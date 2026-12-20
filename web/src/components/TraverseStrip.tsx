import { useId, useMemo } from 'react'
import type { Mode, Terrain } from '../types'
import { MODE_CODE, MODE_LABEL } from '../format'

const W = 1000

interface Props {
  terrain: Terrain
  distance: number
  progress: number
  failX: number | null
  mode: Mode
  height?: number
  detailed?: boolean
}

/** The signature: terrain elevation profile with the rover's route inked along it,
 * ending at a stop-bar where the simulator stopped it, or a finish tick. */
export function TraverseStrip({ terrain, distance, progress, failX, mode, height = 64, detailed = false }: Props) {
  const H = height
  const pad = 8
  const pid = `sand-${useId().replace(/:/g, '')}`
  const geom = useMemo(() => {
    const { x_m, elevation_m } = terrain
    const lo = Math.min(...elevation_m)
    const hi = Math.max(...elevation_m)
    const span = Math.max(hi - lo, 1)
    const X = (x: number) => (x / distance) * W
    const Y = (z: number) => H - pad - ((z - lo) / span) * (H - 2 * pad - 10)
    const pts = x_m.map((x, i) => [X(x), Y(elevation_m[i])] as const)
    const line = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join('')
    const area = `${line}L${W},${H}L0,${H}Z`
    const at = (xm: number) => {
      const i = Math.min(Math.max(Math.floor(xm / terrain.segment_m), 0), x_m.length - 2)
      const f = (xm - x_m[i]) / (x_m[i + 1] - x_m[i] || 1)
      return Y(elevation_m[i] + f * (elevation_m[i + 1] - elevation_m[i]))
    }
    const fields: [number, number][] = []
    terrain.rock_field.forEach((on, i) => {
      if (!on) return
      const a = X(i * terrain.segment_m)
      const b = X((i + 1) * terrain.segment_m)
      const last = fields[fields.length - 1]
      if (last && Math.abs(last[1] - a) < 0.01) last[1] = b
      else fields.push([a, b])
    })
    // soft-sand runs: ground polygons under the contour, filled with stipple
    const sand: string[] = []
    const soft = terrain.soft ?? []
    for (let i = 0; i < soft.length; i++) {
      if (!soft[i]) continue
      let j = i
      while (j + 1 < soft.length && soft[j + 1]) j++
      const seg = pts.slice(i, Math.min(j + 2, pts.length))
      if (seg.length > 1) {
        const top = seg.map(([x, y], k) => `${k ? 'L' : 'M'}${x.toFixed(1)},${(y + 1).toFixed(1)}`).join('')
        sand.push(`${top}L${seg[seg.length - 1][0].toFixed(1)},${H}L${seg[0][0].toFixed(1)},${H}Z`)
      }
      i = j
    }
    const softShare = soft.length ? soft.filter(Boolean).length / soft.length : 0
    return { pts, line, area, X, at, fields, lo, hi, sand, softShare }
  }, [terrain, distance, H])

  const endM = failX ?? progress * distance
  const endX = geom.X(endM)
  const route = useMemo(() => {
    const out: string[] = []
    for (const [x, y] of geom.pts) {
      if (x > endX) break
      out.push(`${out.length ? 'L' : 'M'}${x.toFixed(1)},${(y - 3).toFixed(1)}`)
    }
    out.push(`L${endX.toFixed(1)},${(geom.at(endM) - 3).toFixed(1)}`)
    return out.join('')
  }, [geom, endX, endM])

  const ok = mode === 'SUCCESS'
  const endY = geom.at(endM) - 3
  const pct = (endX / W) * 100

  return (
    <div className={`strip ${ok ? 'is-ok' : 'is-fail'}`}>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true" style={{ height: H }}>
        {geom.sand.length > 0 && (
          <defs>
            <pattern id={pid} width="16" height="6" patternUnits="userSpaceOnUse">
              <rect className="strip-sand-dot" x="0" y="0" width="4" height="1.5" />
              <rect className="strip-sand-dot" x="8" y="3" width="4" height="1.5" />
            </pattern>
          </defs>
        )}
        {geom.fields.map(([a, b], i) => (
          <rect key={i} className="strip-field" x={a} y={H - 5} width={b - a} height={5} />
        ))}
        <path className="strip-ground" d={geom.area} />
        {geom.sand.map((d, i) => (
          <path key={i} className="strip-sand" d={d} fill={`url(#${pid})`} />
        ))}
        <path className="strip-contour" d={geom.line} vectorEffect="non-scaling-stroke" />
        {terrain.stops_m.map((s) => (
          <line
            key={s}
            className={`strip-stop ${s <= endM ? 'reached' : ''}`}
            x1={geom.X(s)}
            x2={geom.X(s)}
            y1={pad - 4}
            y2={geom.at(s) - 6}
            vectorEffect="non-scaling-stroke"
          />
        ))}
        <path className="strip-route" d={route} pathLength={1} vectorEffect="non-scaling-stroke" />
        {!ok && (
          <line className="strip-stopbar" x1={endX} x2={endX} y1={endY - 14} y2={endY + 10} vectorEffect="non-scaling-stroke" />
        )}
        {ok && <line className="strip-finish" x1={W - 1} x2={W - 1} y1={endY - 12} y2={endY + 8} vectorEffect="non-scaling-stroke" />}
      </svg>
      <span
        className={`strip-tag ${pct > 70 ? 'flip' : ''}`}
        style={{ left: `${Math.min(pct, 100)}%` }}
        title={`${MODE_LABEL[mode]} at ${endM.toFixed(0)} m`}
      >
        {ok ? `${distance.toFixed(0)} m` : `${MODE_CODE[mode]} ${endM.toFixed(0)} m`}
      </span>
      {detailed && (
        <div className="strip-axis" aria-hidden="true">
          <span>0 m</span>
          <span>
            relief {(geom.hi - geom.lo).toFixed(0)} m · {terrain.stops_m.length} science stops
            {geom.softShare > 0 && <> · <i className="sand-key" /> soft sand {Math.round(geom.softShare * 100)}%</>}
          </span>
          <span>{distance.toFixed(0)} m</span>
        </div>
      )}
    </div>
  )
}
