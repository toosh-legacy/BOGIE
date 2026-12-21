import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { Catalog, Mode } from '../types'
import { MODE_LABEL, MODES, shortName, SLOT_LABEL } from '../format'
import { getJSON, getMissions, listRuns, ROLE_LABEL, serverUp, STOP_TEXT, type Filters, type MissionInfo, type RunList } from '../runs'

/* Logs: every saved simulation, filtered by mission, by the terrain the design failed on (the
 * mission's "suspects"), and by part used / not used. Subsection: the A/B experiment runs. */

export type LogsTab = 'runs' | 'experiments'
const when = (iso: string) => iso.replace('T', ' ').slice(0, 16)
const pct = (n: number, d: number) => (d ? `${Math.round((100 * n) / d)}%` : '–')

const readFilters = (q: string): Filters => {
  const p = new URLSearchParams(q)
  const f: Filters = {}
  for (const k of ['mission', 'suspect', 'part', 'used', 'mode', 'proposer_won'] as const) {
    const v = p.get(k)
    if (v) (f as Record<string, string>)[k] = v
  }
  return f
}

function WinBar({ s }: { s: RunList['stats'] }) {
  const t = Math.max(s.rounds, 1)
  return (
    <div className="winbar" role="img" aria-label={`Surrogate won ${s.surrogate} of ${s.rounds} rounds, critic ${s.critic}, ties ${s.tie}`}>
      <span className="w-s" style={{ width: `${(100 * s.surrogate) / t}%` }} />
      <span className="w-c" style={{ width: `${(100 * s.critic) / t}%` }} />
    </div>
  )
}

export default function Logs({ tab, query, experiments }: { tab: LogsTab; query: string; experiments: ReactNode }) {
  const f = useMemo(() => readFilters(query), [query])
  const [live, setLive] = useState<boolean | null>(null)
  const [missions, setMissions] = useState<MissionInfo[]>([])
  const [list, setList] = useState<RunList | null>(null)
  const [all, setAll] = useState<RunList | null>(null)
  const [names, setNames] = useState<Record<string, string>>({})
  const [err, setErr] = useState<string | null>(null)
  const [show, setShow] = useState<'runs' | 'iterations'>('runs')

  useEffect(() => { serverUp().then(setLive) }, [])
  useEffect(() => {
    if (live === null) return
    getMissions(live).then(setMissions).catch(() => {})
    listRuns({}, live).then(setAll).catch((e: Error) => setErr(e.message))
  }, [live])
  useEffect(() => {
    if (live === null) return
    listRuns(f, live).then(setList).catch((e: Error) => setErr(e.message))
  }, [live, f])
  useEffect(() => {
    getJSON<Catalog>('./data/catalog.json')
      .then((c) => setNames(Object.fromEntries(Object.values(c.slots).flat().map((p) => [p.id, p.name]))))
      .catch(() => {})
  }, [])

  const set = (k: keyof Filters, v: string) => {
    const p = new URLSearchParams(query)
    if (v) p.set(k, v)
    else p.delete(k)
    if (k === 'mission') p.delete('suspect')
    if (k === 'part' && !v) p.delete('used')
    const s = p.toString()
    location.hash = `#/logs${s ? `?${s}` : ''}`
  }

  const mission = missions.find((m) => m.id === f.mission)
  const suspects = useMemo(() => {
    const src = mission ? [mission] : missions
    const seen = new Map<string, string>()
    for (const m of src) for (const s of m.suspects) seen.set(s.cls, s.label)
    seen.set('open_ground', 'Open ground')
    return [...seen]
  }, [mission, missions])
  const parts = useMemo(() => {
    const by: Record<string, Set<string>> = {}
    for (const r of all?.iterations ?? []) for (const [slot, pid] of Object.entries(r.design.parts)) (by[slot] ??= new Set()).add(pid)
    return Object.entries(by).sort(([a], [b]) => a.localeCompare(b))
  }, [all])
  const mname = (id: string) => shortName(missions.find((m) => m.id === id)?.name ?? id)
  const label = (c: string) => suspects.find(([k]) => k === c)?.[1] ?? c.replace(/_/g, ' ')
  const runLink = (mid: string, rid: string) => `#/mission/${mid}/run/${rid}`

  return (
    <section className="work logs">
      <header className="work-head">
        <div>
          <h1>Logs</h1>
          <p className="lede">Every saved run and every simulated design, {live ? 'from the server’s SQLite store' : 'from the read-only snapshot (start rover-sim serve for your own runs)'}.</p>
        </div>
      </header>
      <nav className="subnav" aria-label="Log sections">
        <a href="#/logs" aria-current={tab === 'runs' ? 'page' : undefined}>Simulation runs</a>
        <a href="#/logs/experiments" aria-current={tab === 'experiments' ? 'page' : undefined}>Experiment runs (A/B search)</a>
      </nav>
      {tab === 'experiments' && <div className="subview">{experiments}</div>}
      {tab === 'runs' && (
        <>
          <div className="filters">
            <label className="field">
              <span>Mission</span>
              <select value={f.mission ?? ''} onChange={(e) => set('mission', e.target.value)}>
                <option value="">All missions</option>
                {missions.map((m) => <option key={m.id} value={m.id}>{shortName(m.name)}</option>)}
              </select>
            </label>
            <label className="field">
              <span>Suspect (failed on)</span>
              <select value={f.suspect ?? ''} onChange={(e) => set('suspect', e.target.value)}>
                <option value="">Any terrain</option>
                {suspects.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label className="field">
              <span>Part</span>
              <select value={f.part ?? ''} onChange={(e) => set('part', e.target.value)}>
                <option value="">Any part</option>
                {f.part && !parts.some(([, ids]) => ids.has(f.part ?? '')) && <option value={f.part}>{names[f.part] ?? f.part}</option>}
                {parts.map(([slot, ids]) => (
                  <optgroup key={slot} label={SLOT_LABEL[slot] ?? slot}>
                    {[...ids].sort().map((id) => <option key={id} value={id}>{names[id] ?? id}</option>)}
                  </optgroup>
                ))}
              </select>
            </label>
            {f.part && (
              <div className="seg" role="group" aria-label="Part used">
                <button type="button" className={f.used !== 'false' ? 'on' : ''} aria-pressed={f.used !== 'false'} onClick={() => set('used', 'true')}>Used</button>
                <button type="button" className={f.used === 'false' ? 'on' : ''} aria-pressed={f.used === 'false'} onClick={() => set('used', 'false')}>Not used</button>
              </div>
            )}
            <label className="field">
              <span>Outcome</span>
              <select value={f.mode ?? ''} onChange={(e) => set('mode', e.target.value)}>
                <option value="">Any outcome</option>
                {MODES.map((m) => <option key={m} value={m}>{MODE_LABEL[m as Mode]}</option>)}
              </select>
            </label>
            <label className="field">
              <span>Round won by</span>
              <select value={f.proposer_won ?? ''} onChange={(e) => set('proposer_won', e.target.value)}>
                <option value="">Either</option>
                <option value="surrogate">Surrogate</option>
                <option value="critic">Critic</option>
                <option value="tie">Tie</option>
              </select>
            </label>
            {query && <a className="btn" href="#/logs">Clear</a>}
          </div>

          {err && <div className="empty" role="alert"><p><strong>Couldn’t load the logs.</strong> {err}</p><p>Run <code>python scripts/web/seed_runs.py</code> or start <code>rover-sim serve</code>.</p></div>}
          {!list && !err && <p className="loading" aria-live="polite">Loading runs…</p>}
          {list && (
            <>
              <div className="log-stats">
                <dl className="margins">
                  <div><dt>Runs</dt><dd>{list.runs.length}</dd></div>
                  <div><dt>Simulated designs</dt><dd>{list.iterations.length}</dd></div>
                  <div><dt>Rounds</dt><dd>{list.stats.rounds}</dd></div>
                  <div><dt>Surrogate won</dt><dd>{list.stats.surrogate} <small>{pct(list.stats.surrogate, list.stats.rounds)}</small></dd></div>
                  <div><dt>Critic won</dt><dd>{list.stats.critic} <small>{pct(list.stats.critic, list.stats.rounds)}</small></dd></div>
                  <div><dt>Kept (improved)</dt><dd>{list.stats.kept}</dd></div>
                </dl>
                <WinBar s={list.stats} />
              </div>
              <div className="seg" role="group" aria-label="Show">
                <button type="button" className={show === 'runs' ? 'on' : ''} aria-pressed={show === 'runs'} onClick={() => setShow('runs')}>Runs <span className="n">{list.runs.length}</span></button>
                <button type="button" className={show === 'iterations' ? 'on' : ''} aria-pressed={show === 'iterations'} onClick={() => setShow('iterations')}>Simulations <span className="n">{list.iterations.length}</span></button>
              </div>
              {show === 'runs' && (
                <div className="table-wrap">
                  <table className="past runs-t">
                    <thead><tr><th>Run</th><th>Mission</th><th className="num">Seed</th><th className="num">Iter.</th><th>Stop</th><th className="num">Score</th><th>Best outcome</th></tr></thead>
                    <tbody>
                      {list.runs.map((r) => (
                        <tr key={r.id} className="click" onClick={() => { location.hash = runLink(r.mission, r.id) }}>
                          <th><a href={runLink(r.mission, r.id)}>{when(r.created_at)}</a></th>
                          <td>{mname(r.mission)}</td>
                          <td className="num">{r.seed}</td>
                          <td className="num">{r.n_iterations}</td>
                          <td>{r.status === 'done' ? (STOP_TEXT[r.stop_reason ?? '']?.split(':')[0] ?? r.stop_reason) : r.status}</td>
                          <td className="num code">{r.start_score?.toFixed(2)} → {r.best_score?.toFixed(2)}</td>
                          <td>{r.best_mode && <span className={`mode m-${r.best_mode}`}>{MODE_LABEL[r.best_mode]}</span>}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!list.runs.length && <p className="fine">No runs match these filters.</p>}
                </div>
              )}
              {show === 'iterations' && (
                <div className="table-wrap">
                  <table className="past iters-t">
                    <thead><tr><th>Mission · run</th><th className="num">#</th><th>Proposer</th><th>Change</th><th className="num">Pred.</th><th className="num">Score</th><th>Outcome</th><th>Failed on</th></tr></thead>
                    <tbody>
                      {list.iterations.slice(0, 400).map((r) => (
                        <tr key={`${r.run_id}-${r.idx}-${r.role}`} className={`click${r.won && r.idx > 0 ? ' won' : ''}`} onClick={() => { location.hash = runLink(r.mission, r.run_id) }}>
                          <th><a href={runLink(r.mission, r.run_id)}>{mname(r.mission)}</a> <small className="muted">seed {r.seed}</small></th>
                          <td className="num">{r.idx}</td>
                          <td><span className={`st-badge p-${r.role}`}>{ROLE_LABEL[r.role]}</span>{r.kept && r.idx > 0 && <span className="rp-tag kept">kept</span>}</td>
                          <td className="chg">{r.change_slot ? <><b>{SLOT_LABEL[r.change_slot] ?? r.change_slot}</b> {names[r.change_new ?? ''] ?? r.change_new}</> : 'Random start'}</td>
                          <td className="num code">{r.pred_mean?.toFixed(2) ?? '–'}</td>
                          <td className="num code">{r.score.toFixed(3)}</td>
                          <td><span className={`mode m-${r.sim_mode}`}>{MODE_LABEL[r.sim_mode]}</span></td>
                          <td>{r.fail_terrain.map(label).join(', ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {list.iterations.length > 400 && <p className="fine">Showing the first 400 of {list.iterations.length}; narrow the filters.</p>}
                  {!list.iterations.length && <p className="fine">No simulations match these filters.</p>}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  )
}
