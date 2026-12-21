import { useEffect, useState } from 'react'
import type { StudioIndex } from '../types'
import { MODE_LABEL, shortName } from '../format'

/* Past missions: one line per mission, picking one makes it the current mission. */

export default function PastMissions({ current, onPick }: { current: string; onPick: (id: string) => void }) {
  const [index, setIndex] = useState<StudioIndex | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    fetch('./data/studio/index.json')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setIndex)
      .catch((e: Error) => setErr(e.message))
  }, [])
  const studio = new Set(index?.missions.map((m) => m.id) ?? [])
  const rows = index?.past ?? []
  return (
    <section className="work">
      <header className="work-head">
        <div>
          <h1>Past missions</h1>
          <p className="lede">How designs fared on every mission we've simulated. Pick one to make it the current mission.</p>
        </div>
      </header>
      {err && <div className="empty" role="alert"><p><strong>Couldn't load the mission summary.</strong> {err}</p><p>Run <code>python scripts/web/export_studio.py --summary-only</code>.</p></div>}
      {!index && !err && <p className="loading">Loading missions…</p>}
      {rows.length > 0 && (
        <div className="table-wrap">
          <table className="past">
            <thead>
              <tr>
                <th scope="col">Mission</th>
                <th scope="col" className="num">Route</th>
                <th scope="col" className="num">Designs finishing</th>
                <th scope="col">Main hazard</th>
                <th scope="col">Best design</th>
                <th scope="col"><span className="visually-hidden">Open</span></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.id} className={m.id === current ? 'on' : ''}>
                  <th scope="row">
                    {shortName(m.name)}
                    <span className="past-tags">
                      <span className="muted">{m.body}</span>
                      {m.real_route && <span className="kind-tag">real DTM</span>}
                      {studio.has(m.id) && <span className="kind-tag">studio replay</span>}
                    </span>
                  </th>
                  <td className="num">{(m.distance_m / 1000).toFixed(m.distance_m < 1000 ? 2 : 1)} km</td>
                  <td className="num">
                    <span className="past-bar" aria-hidden="true"><i style={{ width: `${Math.round(m.success_rate * 100)}%` }} /></span>
                    {Math.round(m.success_rate * 100)}% <span className="muted">of {m.designs}</span>
                  </td>
                  <td>{m.key_hazard ? <span className={`mode m-${m.key_hazard}`}>{MODE_LABEL[m.key_hazard]}</span> : '–'}</td>
                  <td>{m.best ? <>{m.best.label} <span className="muted">· {m.best.score.toFixed(2)}</span></> : '–'}</td>
                  <td>
                    <button type="button" className="btn" onClick={() => onPick(m.id)} aria-label={`Make ${shortName(m.name)} the current mission`}>
                      {m.id === current ? 'Current' : 'Open'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
