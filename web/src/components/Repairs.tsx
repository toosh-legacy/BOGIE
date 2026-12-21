import type { AppData, RepairCase } from '../types'
import { MODE_LABEL, SLOT_LABEL, fmt, partName, short } from '../format'
import { TraverseStrip } from './TraverseStrip'

function Half({ c, k, data }: { c: RepairCase; k: 'before' | 'after'; data: AppData }) {
  const s = c.sim[k]
  return (
    <div className={`half ${k}`}>
      <div className="half-head">
        <span className="which">{k === 'before' ? 'Before' : 'After'}</span>
        <span className="code muted">{short(c[k].hash)}</span>
        <span className={`mode m-${s.mode}`}>{MODE_LABEL[s.mode]}</span>
      </div>
      <div className="sheet-draw" dangerouslySetInnerHTML={{ __html: c.side_svg[k] }} />
      <TraverseStrip terrain={data.terrain} distance={data.mission.distance_m} progress={s.progress} failX={s.fail_x_m} mode={s.mode} />
      <p className="half-foot">score {fmt(s.score, 3)}</p>
    </div>
  )
}

const MODE_RE = new RegExp(`\\b(${Object.keys(MODE_LABEL).join('|')})\\b`, 'g')
const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1)

export function RepairsView({ data }: { data: AppData }) {
  const { summary, cases } = data.repairs
  const names: Record<string, string> = Object.fromEntries(Object.values(data.catalog.slots).flat().map((p) => [p.id, partName(p.name)]))
  const ids = new RegExp(`\\b(${Object.keys(names).sort((x, y) => y.length - x.length).join('|') || '(?!)'})\\b`, 'g') // part ids are [a-z0-9_]
  /** "battery: batt_sojourner -> battery_syn0_013 (ENERGY_DEATH: …)" in catalog names and plain words */
  const readable = (t: string) =>
    cap(
      t.replace(/^(\w+): /, (_, slot: string) => `${SLOT_LABEL[slot] ?? slot}: `)
        .replace(ids, (id) => names[id] ?? id)
        .replace(/ -> /g, ' → ')
        .replace(MODE_RE, (m) => MODE_LABEL[m as keyof typeof MODE_LABEL].toLowerCase()),
    )
  if (!summary) {
    return (
      <section className="work">
        <header className="work-head"><h1>Repairs</h1></header>
        <div className="empty">
          <p><strong>No repair run exported yet.</strong></p>
          <p>Run the repair experiment, then <code>python scripts/web/export_web.py</code>.</p>
        </div>
      </section>
    )
  }
  const modes = Object.entries(summary.by_mode).sort((a, b) => b[1].n - a[1].n)
  return (
    <section className="work" aria-labelledby="rep-h">
      <header className="work-head">
        <div>
          <h1 id="rep-h">Diagnose, swap, re-drive</h1>
          <p className="lede">
            A failed rover is diagnosed from where and how it stopped, one part is swapped toward the cause, and the design is
            driven again. A change is kept only if the simulator agrees it helped. Every after-strip below is a fresh simulation.
          </p>
        </div>
      </header>
      <div className="rep-stats">
        <p className="big">
          <strong>{summary.repaired_to_success} of {summary.random_failed}</strong> randomly generated failures repaired to a
          completed traverse ({Math.round(summary.rate * 100)}%), using {fmt(summary.mean_sims_used, 1)} simulator runs on average.
        </p>
        <table className="by-mode">
          <thead>
            <tr><th scope="col">Failure mode</th><th scope="col" className="num">Failed</th><th scope="col" className="num">Repaired</th><th scope="col" className="num">Rate</th></tr>
          </thead>
          <tbody>
            {modes.map(([m, v]) => (
              <tr key={m}>
                <th scope="row"><span className={`mode m-${m}`}>{MODE_LABEL[m as keyof typeof MODE_LABEL] ?? m}</span></th>
                <td className="num">{v.n}</td>
                <td className="num">{v.fixed}</td>
                <td className="num">{Math.round((v.fixed / v.n) * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ol className="cases">
        {cases.map((c) => (
          <li key={c.before.hash}>
            <article className="case" aria-label={c.label}>
              <header className="case-head">
                <h2>{cap(c.label.replace(/\(([A-Z_]+)\)/, (_, m: string) => `· ${MODE_LABEL[m as keyof typeof MODE_LABEL]?.toLowerCase() ?? m}`))}</h2>
                {c.sims_used != null && <span className="muted">{c.sims_used} simulator {c.sims_used === 1 ? "run" : "runs"}</span>}
              </header>
              <div className="pair">
                <Half c={c} k="before" data={data} />
                <div className="arrow" aria-hidden="true">
                  <svg viewBox="0 0 24 24" width="22" height="22"><path d="M4 12h15M13 6l6 6-6 6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
                </div>
                <Half c={c} k="after" data={data} />
              </div>
              <div className="case-notes">
                <div>
                  <h3>Changed</h3>
                  <ul className="diff">
                    {Object.entries(c.diff.parts).map(([slot, [a, b]]) => (
                      <li key={slot}><span className="slot">{SLOT_LABEL[slot] ?? slot}</span> <del title={a}>{names[a] ?? a}</del> → <ins title={b}>{names[b] ?? b}</ins></li>
                    ))}
                    {Object.entries(c.diff.knobs).map(([k, [a, b]]) => (
                      <li key={k}><span className="slot">{k.replace(/_/g, ' ')}</span> <del>{fmt(a, 2)}</del> → <ins>{fmt(b, 2)}</ins></li>
                    ))}
                  </ul>
                </div>
                <div>
                  <h3>Diagnosis</h3>
                  <ul className="why">{c.evidence.map((e, i) => <li key={i}>{readable(e)}</li>)}</ul>
                </div>
                <div>
                  <h3>Steps</h3>
                  <ol className="why">{c.why.map((e, i) => <li key={i}>{readable(e)}</li>)}</ol>
                </div>
              </div>
              {c.stale && <p className="fine">Recorded with an earlier parts catalog; shown as stored, not re-simulated.</p>}
              {!c.stale && !c.consistent && <p className="warn">Re-simulation on this terrain disagrees with the stored repair record.</p>}
            </article>
          </li>
        ))}
      </ol>
    </section>
  )
}
