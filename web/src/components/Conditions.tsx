import type { Mission, Terrain } from '../types'
import { humanize } from '../format'

const DRIVE: Record<string, string> = {
  empirical: 'Empirical slip',
  terramechanics: 'Bekker-Wong terramechanics',
}

/** Mission conditions: soil, drive model, environment preset and the per-sol
 * sunlight the simulator sees (transmission x array dust), storm sols shaded. */
export function Conditions({ mission, terrain }: { mission: Mission; terrain: Terrain }) {
  const soft = terrain.soft ?? []
  const softShare = soft.length ? soft.filter(Boolean).length / soft.length : 0
  const env = mission.environment ?? null
  return (
    <section className="conditions" aria-labelledby="cond-h">
      <div className="cond-text">
        <h2 id="cond-h">Conditions</h2>
        <p className="cond-name">{mission.name}</p>
        <dl>
          <div><dt>Soil</dt><dd>{humanize(mission.soil ?? 'mars_regolith_nominal')}</dd></div>
          <div>
            <dt>Soft patches</dt>
            <dd>
              {softShare > 0 ? (
                <><i className="sand-key" /> {humanize(mission.soft_soil ?? '')}, {Math.round(softShare * 100)}% of route</>
              ) : (
                'None'
              )}
            </dd>
          </div>
          <div><dt>Drive model</dt><dd>{DRIVE[mission.drive_model ?? 'empirical'] ?? mission.drive_model}</dd></div>
          <div><dt>Environment</dt><dd>{humanize(mission.environment_preset ?? 'benign')}</dd></div>
        </dl>
        {mission.route && (
          <p className="cond-prov">
            Real terrain: HiRISE DTM <span className="code">{mission.route.dtm ?? mission.route.id}</span>. Slope, side slope and
            elevation follow the recorded drive path; rocks and soil are still modelled. {mission.route.credit && <span className="muted">{mission.route.credit}.</span>}
          </p>
        )}
      </div>
      {env ? (
        <SolChart mission={mission} env={env} />
      ) : (
        <p className="cond-benign muted">
          Benign environment: the simulator holds sky, array cleanliness and power sources constant for every sol.
        </p>
      )}
    </section>
  )
}

function SolChart({ mission, env }: { mission: Mission; env: NonNullable<Mission['environment']> }) {
  const n = Math.max(1, Math.min(env.tau.length, Math.ceil(mission.max_sols)))
  const W = 560
  const H = 120
  const L = 34
  const R = 8
  const T = 8
  const B = 20
  const X = (k: number) => L + (k / n) * (W - L - R)
  const Y = (v: number) => T + (1 - Math.max(0, Math.min(1, v))) * (H - T - B)
  const sun = Array.from({ length: n }, (_, k) => env.solar_transmission_factor[k] * env.dust_factor[k])
  const step = (vals: number[]) => vals.map((v, k) => `${k ? 'L' : 'M'}${X(k).toFixed(1)},${Y(v).toFixed(1)}H${X(k + 1).toFixed(1)}`).join('')
  const rtg = env.rtg_factor.slice(0, n)
  const rtgVaries = rtg.some((v) => Math.abs(v - rtg[0]) > 1e-3 || Math.abs(v - 1) > 1e-3)
  const storms: [number, number][] = []
  for (let k = 0; k < n; k++) {
    if (!env.storm[k]) continue
    const a = k
    while (k + 1 < n && env.storm[k + 1]) k++
    storms.push([a, k + 1])
  }
  const tick = n <= 12 ? 1 : n <= 40 ? 5 : n <= 120 ? 10 : n <= 400 ? 50 : 100
  const ticks = Array.from({ length: Math.floor(n / tick) + 1 }, (_, i) => i * tick)
  const lo = Math.min(...sun)
  const stormSols = storms.reduce((a, [s, e]) => a + e - s, 0)
  return (
    <figure className="cond-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Sunlight reaching the arrays per sol, lowest ${Math.round(lo * 100)}%, ${stormSols} storm sols`}>
        {storms.map(([a, b]) => (
          <rect key={a} className="cond-storm" x={X(a)} y={T} width={X(b) - X(a)} height={H - T - B} />
        ))}
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line className="soc-grid" x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} />
            <text className="soc-tick" x={L - 6} y={Y(v) + 3} textAnchor="end">{Math.round(v * 100)}%</text>
          </g>
        ))}
        {ticks.map((k) => (
          <text key={k} className="soc-tick" x={X(k)} y={H - 5} textAnchor="middle">{k}</text>
        ))}
        {rtgVaries && <path className="cond-rtg" d={step(rtg)} />}
        <path className="cond-sun" d={step(sun)} />
      </svg>
      <figcaption>
        <span><i className="k-sun" /> sunlight on arrays (sky transmission × dust)</span>
        {rtgVaries && <span><i className="k-rtg" /> RTG output</span>}
        {storms.length > 0 && <span><i className="k-storm" /> storm sols</span>}
        <span className="muted">x: sol</span>
      </figcaption>
    </figure>
  )
}
