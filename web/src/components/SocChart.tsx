import type { Mission } from '../types'

interface Props {
  trace: [number, number, number][]
  mission: Mission
}

/** Battery state of charge over mission time, nights shaded. */
export function SocChart({ trace, mission }: Props) {
  if (!trace.length) return <p className="muted">No trace recorded.</p>
  const W = 560
  const H = 150
  const L = 36
  const B = 22
  const tEnd = Math.max(trace[trace.length - 1][0], mission.sol_length_h)
  const X = (t: number) => L + (t / tEnd) * (W - L - 8)
  const Y = (s: number) => 8 + (1 - s) * (H - B - 8)
  const nights: [number, number][] = []
  for (let k = 0; k * mission.sol_length_h < tEnd; k++) {
    const a = k * mission.sol_length_h + mission.daylight_hours
    const b = (k + 1) * mission.sol_length_h
    if (a < tEnd) nights.push([a, Math.min(b, tEnd)])
  }
  const line = trace.map(([t, , s], i) => `${i ? 'L' : 'M'}${X(t).toFixed(1)},${Y(s).toFixed(1)}`).join('')
  const area = `${line}L${X(trace[trace.length - 1][0]).toFixed(1)},${Y(0)}L${X(trace[0][0]).toFixed(1)},${Y(0)}Z`
  const sols = Math.ceil(tEnd / mission.sol_length_h)
  return (
    <svg className="soc" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Battery state of charge over the mission">
      {nights.map(([a, b], i) => (
        <rect key={i} className="soc-night" x={X(a)} y={8} width={X(b) - X(a)} height={H - B - 8} />
      ))}
      {[0, 0.25, 0.5, 0.75, 1].map((s) => (
        <g key={s}>
          <line className="soc-grid" x1={L} x2={W - 8} y1={Y(s)} y2={Y(s)} />
          <text className="soc-tick" x={L - 6} y={Y(s) + 3} textAnchor="end">
            {Math.round(s * 100)}%
          </text>
        </g>
      ))}
      {Array.from({ length: sols + 1 }, (_, k) => (
        <text key={k} className="soc-tick" x={X(k * mission.sol_length_h)} y={H - 6} textAnchor="middle">
          sol {k}
        </text>
      ))}
      <path className="soc-area" d={area} />
      <path className="soc-line" d={line} />
    </svg>
  )
}
