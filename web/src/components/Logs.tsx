import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { Catalog, Mode } from '../types'
import { MODE_LABEL, MODES, partName, shortName, SLOT_LABEL } from '../format'
import { changesOf, getJSON, getMissions, listRuns, ROLE_LABEL, runStatusText, serverUp, type Filters, type IterRow, type MissionInfo, type RunList } from '../runs'

/* Logs: every saved simulation, filtered by mission, by the terrain the design failed on (the
 * mission's "suspects"), and by part used / not used. Subsection: the A/B experiment runs. */

export type LogsTab = 'runs' | 'experiments'
const when = (iso: string) => iso.replace('T', ' ').slice(0, 16)
const pct = (n: number, d: number) => (d ? `${Math.round((100 * n) / d)}%` : '–')

const readFilters = (q: string): Filters => {
  const p = new URLSearchParams(q)
  const f: Filters = {}
  for (const k of ['mission', 'suspect', 'part', 'used', 'mode', 'proposer_won', 'changes'] as const) {
    const v = p.get(k)
    if (v) (f as Record<string, string>)[k] = v
  }
  return f
}

function WinBar({ s }: { s: RunList['stats'] }) {
  const t = Math.max(s.rounds, 1)
  return (
    <div className="winbar-wrap">
      <div className="winbar" role="img" aria-label={`Surrogate won ${s.surrogate} of ${s.rounds} rounds, critic ${s.critic}, ties ${s.tie}`}>
        <span className="w-s" style={{ width: `${(100 * s.surrogate) / t}%` }} />
        <span className="w-c" style={{ width: `${(100 * s.critic) / t}%` }} />
      </div>
      <p className="rp-key fine" aria-hidden="true"><i className="k-ws" /> surrogate won <i className="k-wc" /> critic won <i className="k-wt" /> tie (neither improved)</p>
    </div>
  )
}

const PAGE = 50
const FILTER_LABEL: Record<string, string> = { mission: 'Mission', suspect: 'Failed on', part: 'Part', mode: 'Outcome', proposer_won: 'Won by', changes: 'Changes' }
const KNOB_LABEL: Record<string, string> = { drive_speed_frac: 'Drive speed', array_tilt_deg: 'Array tilt' }

export default function Logs({ tab, query, experiments }: { tab: LogsTab; query: string; experiments: ReactNode }) {
  const f = useMemo(() => readFilters(query), [query])
  const [live, setLive] = useState<boolean | null>(null)
  const [missions, setMissions] = useState<MissionInfo[]>([])
  const [list, setList] = useState<RunList | null>(null)
  const [all, setAll] = useState<RunList | null>(null)
  const [names, setNames] = useState<Record<string, string>>({})
  const [err, setErr] = useState<string | null>(null)
  const [show, setShow] = useState<'runs' | 'iterations'>('runs')
  const [page, setPage] = useState(0)
  useEffect(() => setPage(0), [query, show])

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
  const pname = (id: string) => partName(names[id] ?? id)
  const changeCell = (r: IterRow) => {
    const cs = changesOf(r)
    if (!cs.length) return r.change_slot ? <><b>{SLOT_LABEL[r.change_slot] ?? r.change_slot}</b> {r.change_new ? pname(r.change_new) : ''}</> : 'Random start'
    return (
      <>
        {cs.length > 1 && <span className="rp-tag multi">{cs.length} changes</span>}
        {cs.map((c, i) => (
          <span key={i}>{i > 0 && ' · '}<b>{c.kind === 'part' ? SLOT_LABEL[c.slot] ?? c.slot : KNOB_LABEL[c.name] ?? c.name}</b> {c.kind === 'part' ? pname(c.new) : `${c.new}`}</span>
        ))}
      </>
    )
  }
  const chipText = (k: string, v: string): string =>
    k === 'mission' ? mname(v)
      : k === 'suspect' ? label(v)
        : k === 'part' ? `${pname(v)}${f.used === 'false' ? ' (not used)' : ''}`
          : k === 'mode' ? MODE_LABEL[v as Mode] ?? v
            : k === 'proposer_won' ? (v === 'tie' ? 'Tie' : ROLE_LABEL[v as 'surrogate' | 'critic'] ?? v)
              : k === 'changes' ? (v === 'multi' ? 'Two or more' : 'One') : v
  const active = (Object.keys(FILTER_LABEL) as (keyof Filters)[]).filter((k) => f[k])

  // simulations grouped by run; a page holds PAGE rows, groups never repeat the mission per row
  const groups = useMemo(() => {
    const rows = list?.iterations ?? []
    const out: { run: string; mission: string; seed: number; rows: IterRow[] }[] = []
    for (const r of rows) {
      const g = out[out.length - 1]
      if (g && g.run === r.run_id) g.rows.push(r)
      else out.push({ run: r.run_id, mission: r.mission, seed: r.seed, rows: [r] })
    }
    return out
  }, [list])
  const nRows = list?.iterations.length ?? 0
  const pages = Math.max(1, Math.ceil(nRows / PAGE))
  const pageGroups = useMemo(() => {
    const lo = page * PAGE, hi = lo + PAGE
    let at = 0
    const out: typeof groups = []
    for (const g of groups) {
      const a = Math.max(lo - at, 0), b = Math.min(hi - at, g.rows.length)
      if (b > a) out.push({ ...g, rows: g.rows.slice(a, b) })
      at += g.rows.length
      if (at >= hi) break
    }
    return out
  }, [groups, page])
  const runOf = (id: string) => list?.runs.find((r) => r.id === id) ?? all?.runs.find((r) => r.id === id)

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
              <span>Terrain failed on</span>
              <select value={f.suspect ?? ''} onChange={(e) => set('suspect', e.target.value)}>
                <option value="">Any terrain</option>
                {suspects.map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label className="field">
              <span>Part</span>
              <select value={f.part ?? ''} onChange={(e) => set('part', e.target.value)}>
                <option value="">Any part</option>
                {f.part && !parts.some(([, ids]) => ids.has(f.part ?? '')) && <option value={f.part}>{pname(f.part)}</option>}
                {parts.map(([slot, ids]) => (
                  <optgroup key={slot} label={SLOT_LABEL[slot] ?? slot}>
                    {[...ids].sort().map((id) => <option key={id} value={id} title={names[id]}>{pname(id)}</option>)}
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
            <label className="field">
              <span>Changes per proposal</span>
              <select value={f.changes ?? ''} onChange={(e) => set('changes', e.target.value)}>
                <option value="">Any</option>
                <option value="single">One</option>
                <option value="multi">Two or more</option>
              </select>
            </label>
          </div>
          {active.length > 0 && (
            <ul className="fchips" aria-label="Active filters">
              {active.map((k) => (
                <li key={k}>
                  <button type="button" className="fchip" onClick={() => set(k, '')} aria-label={`Remove filter ${FILTER_LABEL[k]}: ${chipText(k, f[k] ?? '')}`}>
                    <span className="muted">{FILTER_LABEL[k]}</span> {chipText(k, f[k] ?? '')}
                    <svg viewBox="0 0 12 12" width="10" height="10" aria-hidden="true"><path d="M3 3l6 6M9 3l-6 6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>
                  </button>
                </li>
              ))}
              {active.length > 1 && <li><a className="fchip-clear" href="#/logs">Clear all</a></li>}
            </ul>
          )}

          {err && <div className="empty" role="alert"><p><strong>Couldn’t load the logs.</strong> {err}</p><p>Run <code>python scripts/web/seed_runs.py</code> or start <code>rover-sim serve</code>.</p></div>}
          {!list && !err && <p className="loading" aria-live="polite">Loading runs…</p>}
          {list && (
            <>
              <div className="log-stats">
                <dl className="margins">
                  <div><dt>Rounds</dt><dd>{list.stats.rounds}</dd></div>
                  <div><dt>Ties</dt><dd>{list.stats.tie} <small>{pct(list.stats.tie, list.stats.rounds)}</small></dd></div>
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
                          <td className={r.status === 'done' ? undefined : `st-${r.status}`}>{runStatusText(r)}</td>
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
                    <thead><tr><th className="num">#</th><th>Proposer</th><th>Change</th><th className="num">Pred.</th><th className="num">Score</th><th>Outcome</th><th>Failed on</th></tr></thead>
                    {pageGroups.map((g) => {
                      const run = runOf(g.run)
                      return (
                        <tbody key={g.run}>
                          <tr className="grp">
                            <th colSpan={7} scope="rowgroup">
                              <a href={runLink(g.mission, g.run)}>{mname(g.mission)}</a>
                              <span className="muted"> · seed {g.seed}{run ? ` · ${when(run.created_at)}` : ''}</span>
                              {run?.start_score != null && run.best_score != null && <span className="code muted"> · {run.start_score.toFixed(2)} → {run.best_score.toFixed(2)}</span>}
                            </th>
                          </tr>
                          {g.rows.map((r) => (
                            <tr key={`${r.run_id}-${r.idx}-${r.role}`} className={`click${r.won && r.idx > 0 ? ' won' : ''}`} onClick={() => { location.hash = runLink(r.mission, r.run_id) }}>
                              <td className="num">{r.idx}</td>
                              <td><span className={`st-badge p-${r.role}`}>{ROLE_LABEL[r.role]}</span>{r.kept && r.idx > 0 && <span className="rp-tag kept">kept</span>}</td>
                              <td className="chg" title={r.change_label ?? undefined}>{changeCell(r)}</td>
                              <td className="num code">{r.pred_mean?.toFixed(2) ?? '–'}</td>
                              <td className="num code">{r.score.toFixed(3)}</td>
                              <td><span className={`mode m-${r.sim_mode}`}>{MODE_LABEL[r.sim_mode]}</span></td>
                              <td>{r.fail_terrain.map(label).join(', ')}</td>
                            </tr>
                          ))}
                        </tbody>
                      )
                    })}
                  </table>
                  {!nRows && <p className="fine">No simulations match these filters.</p>}
                  {pages > 1 && (
                    <nav className="pager" aria-label="Simulation pages">
                      <button type="button" className="btn" onClick={() => setPage((p) => p - 1)} disabled={page === 0}>Previous</button>
                      <span className="fine">Rows {page * PAGE + 1}–{Math.min((page + 1) * PAGE, nRows)} of {nRows}</span>
                      <button type="button" className="btn" onClick={() => setPage((p) => p + 1)} disabled={page >= pages - 1}>Next</button>
                    </nav>
                  )}
                </div>
              )}
            </>
          )}
        </>
      )}
    </section>
  )
}
