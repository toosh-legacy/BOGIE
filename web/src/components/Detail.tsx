import { Suspense, lazy, useEffect, useRef, useState } from 'react'
import type { GalleryEntry, MissionBundle } from '../types'
import { MODE_LABEL, SLOT_LABEL, fmt, kg } from '../format'
import { TraverseStrip } from './TraverseStrip'
import { SocChart } from './SocChart'

const Rover3D = lazy(() => import('./Rover3D'))

export function Detail({ entry, bundle: data, onClose }: { entry: GalleryEntry; bundle: MissionBundle; onClose: () => void }) {
  const ref = useRef<HTMLElement>(null)
  const [tab, setTab] = useState<'drawings' | '3d'>('drawings')
  const r = entry.result
  useEffect(() => {
    ref.current?.focus()
    const onKey = (ev: KeyboardEvent) => ev.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [entry.hash, onClose])

  const margins = [
    { k: 'Distance reached', v: `${(r.progress * data.mission.distance_m).toFixed(0)} / ${data.mission.distance_m.toFixed(0)} m` },
    { k: 'Mission time', v: `${fmt(r.time_sols, 2)} sols` },
    { k: 'Driving', v: `${fmt(r.drive_hours, 1)} h` },
    { k: 'Lowest charge', v: `${Math.round(r.energy_margin * 100)}%` },
    { k: 'Tip margin', v: `${fmt(r.stability_margin_deg, 1)}°`, bad: r.stability_margin_deg < 0 },
    { k: 'Night heat margin', v: `${r.thermal_margin_w.toFixed(0)} W`, bad: r.thermal_margin_w < 0 },
    { k: 'Science stops', v: `${r.stops_reached} / ${data.mission.science_stops}` },
    { k: 'Score', v: fmt(r.score, 3) },
  ]

  return (
    <aside className="detail" aria-labelledby="detail-h" tabIndex={-1} ref={ref}>
      <header className="detail-head">
        <div>
          <h2 id="detail-h">{entry.label}</h2>
          <p className="code muted">{entry.hash} · {kg(entry.mass_kg)} kg · {entry.kind === 'reconstruction' ? 'flown rover' : entry.kind}</p>
        </div>
        <button className="btn ghost" onClick={onClose} aria-label="Close design detail">
          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
          Close
        </button>
      </header>
      <p className={`verdict m-${r.mode}`}>
        <strong>{MODE_LABEL[r.mode]}</strong>
        {r.mode === 'SUCCESS'
          ? ` in ${fmt(r.time_sols, 1)} sols with ${Math.round(r.energy_margin * 100)}% lowest charge.`
          : ` at ${(r.fail_x_m ?? 0).toFixed(0)} m, ${Math.round(r.progress * 100)}% of the traverse.`}
      </p>
      <TraverseStrip
        terrain={data.terrain}
        distance={data.mission.distance_m}
        progress={r.progress}
        failX={r.fail_x_m}
        mode={r.mode}
        height={96}
        detailed
      />
      <div>
        <div className="tabs view-tabs" role="tablist" aria-label="Design views">
          {(['drawings', '3d'] as const).map((t) => (
            <button
              key={t}
              role="tab"
              id={`tab-${t}`}
              aria-selected={tab === t}
              aria-controls={`panel-${t}`}
              className={tab === t ? 'on' : ''}
              onClick={() => setTab(t)}
            >
              {t === 'drawings' ? 'Drawings' : '3D'}
            </button>
          ))}
        </div>
        <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`}>
          {tab === 'drawings' ? (
            <div className="views">
              <figure dangerouslySetInnerHTML={{ __html: entry.side_svg }} />
              <figure dangerouslySetInnerHTML={{ __html: entry.top_svg }} />
            </div>
          ) : entry.geometry ? (
            <Suspense fallback={<div className="v3d-stage v3d-loading">Loading 3D viewer…</div>}>
              <Rover3D
                key={entry.hash}
                hash={entry.hash}
                geometry={entry.geometry}
                terrain={data.terrain}
                distance={data.mission.distance_m}
                failX={r.fail_x_m}
                progress={r.progress}
                mode={r.mode}
              />
            </Suspense>
          ) : (
            <p className="empty">No layout exported for this design. Re-run <code>python scripts/web/export_web.py</code>.</p>
          )}
        </div>
      </div>
      {(entry.cad || entry.mujoco) && (
        <section>
          <h3>Higher-fidelity checks</h3>
          <dl className="margins">
            {entry.cad && (
              <div className={entry.cad.passed ? '' : 'bad'}>
                <dt>CAD checks</dt>
                <dd>
                  {entry.cad.passed
                    ? 'pass'
                    : `fail (${Object.entries(entry.cad.failures).map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`).join('; ')})`}
                </dd>
              </div>
            )}
            {entry.mujoco && (
              <div className={entry.mujoco.passed ? '' : 'bad'}>
                <dt>MuJoCo drive</dt>
                <dd>
                  {entry.mujoco.distance_m.toFixed(1)} / {entry.mujoco.section_m.toFixed(0)} m,{' '}
                  {{ pass: 'pass', stall: 'stuck', high_centre: 'stuck (high-centred)', tip: 'tipped' }[entry.mujoco.outcome]}
                </dd>
              </div>
            )}
          </dl>
          <p className="fine">
            CAD: OpenCascade solids checked for wheel and moving-part collisions, ground contact, suspension swing and mass
            properties. MuJoCo: the CAD-built rover driven over the hardest window of the route.
          </p>
        </section>
      )}
      <section>
        <h3>Battery over the mission</h3>
        <SocChart trace={entry.soc_trace} mission={data.mission} />
      </section>
      <section>
        <h3>Margins</h3>
        <dl className="margins">
          {margins.map((m) => (
            <div key={m.k} className={m.bad ? 'bad' : ''}>
              <dt>{m.k}</dt>
              <dd>{m.v}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section>
        <h3>Parts</h3>
        <table className="parts">
          <thead>
            <tr><th scope="col">Slot</th><th scope="col">Part</th><th scope="col" className="num">Mass</th></tr>
          </thead>
          <tbody>
            {Object.entries(entry.parts).map(([slot, p]) => (
              <tr key={slot}>
                <th scope="row">{SLOT_LABEL[slot] ?? slot}</th>
                <td>
                  {p.name}
                  {p.estimated && <abbr className="est" title="Contains engineering estimates, not published values">est.</abbr>}
                </td>
                <td className="num">{kg(p.mass_kg)} kg</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="fine">
          Array tilt {fmt(entry.design.array_tilt_deg, 1)}° · drive speed {Math.round(entry.design.drive_speed_frac * 100)}% of motor maximum.
        </p>
      </section>
    </aside>
  )
}
