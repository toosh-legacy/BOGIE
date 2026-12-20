import { useMemo, useState } from 'react'
import type { GalleryEntry, MissionBundle, Mode } from '../types'
import { MODES, MODE_LABEL, fmt, kg, short, shortName } from '../format'
import { TraverseStrip } from './TraverseStrip'
import { Detail } from './Detail'
import { Conditions } from './Conditions'

type Sort = 'stopped' | 'score' | 'mass' | 'progress'

export function GalleryView({ bundle }: { bundle: MissionBundle }) {
  const { gallery, terrain, mission } = bundle
  const [mode, setMode] = useState<Mode | 'ALL'>('ALL')
  const [kind, setKind] = useState<'all' | 'reconstruction' | 'synthetic'>('all')
  const [sort, setSort] = useState<Sort>('stopped')
  const [selected, setSelected] = useState<string | null>(null)

  const counts = useMemo(() => {
    const c: Partial<Record<Mode, number>> = {}
    for (const e of gallery.entries) c[e.result.mode] = (c[e.result.mode] ?? 0) + 1
    return c
  }, [gallery])

  const rows = useMemo(() => {
    const r = gallery.entries.filter(
      (e) => (mode === 'ALL' || e.result.mode === mode) && (kind === 'all' || e.kind === kind),
    )
    if (sort === 'stopped') {
      // failures first, earliest stop first; then completed designs by score
      const ok = (e: GalleryEntry) => (e.result.mode === 'SUCCESS' ? 1 : 0)
      return [...r].sort((a, b) => ok(a) - ok(b) || (ok(a) ? b.result.score - a.result.score : a.result.progress - b.result.progress))
    }
    const key = (e: GalleryEntry) => (sort === 'mass' ? e.mass_kg : sort === 'progress' ? e.result.progress : e.result.score)
    return [...r].sort((a, b) => key(b) - key(a))
  }, [gallery, mode, kind, sort])

  const sel = gallery.entries.find((e) => e.hash === selected) ?? null

  return (
    <div className={`gallery-layout ${sel ? 'has-detail' : ''}`}>
      <section className="work" aria-labelledby="gallery-h">
        <header className="work-head">
          <div>
            <h1 id="gallery-h">Design sheets</h1>
            <p className="lede">
              {gallery.entries.length} rovers driven {mission.distance_m.toFixed(0)} m on {shortName(mission.name)}, terrain seed{' '}
              {gallery.terrain_seed}. Each strip is the traverse; the ink stops where the simulator stopped the rover.
            </p>
          </div>
        </header>
        <Conditions mission={mission} terrain={terrain} />
        <div className="filters" role="group" aria-label="Filters">
          <div className="seg" role="radiogroup" aria-label="Outcome">
            <button role="radio" aria-checked={mode === 'ALL'} className={mode === 'ALL' ? 'on' : ''} onClick={() => setMode('ALL')}>
              All <span className="n">{gallery.entries.length}</span>
            </button>
            {MODES.filter((m) => counts[m]).map((m) => (
              <button
                key={m}
                role="radio"
                aria-checked={mode === m}
                className={`${mode === m ? 'on' : ''} m-${m}`}
                onClick={() => setMode(m)}
              >
                {MODE_LABEL[m]} <span className="n">{counts[m]}</span>
              </button>
            ))}
          </div>
          <label className="field">
            <span>Source</span>
            <select value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
              <option value="all">All designs</option>
              <option value="reconstruction">Flown rovers</option>
              <option value="synthetic">Synthetic</option>
            </select>
          </label>
          <label className="field">
            <span>Sort</span>
            <select value={sort} onChange={(e) => setSort(e.target.value as Sort)}>
              <option value="stopped">Failures first</option>
              <option value="score">Score</option>
              <option value="progress">Distance reached</option>
              <option value="mass">Mass</option>
            </select>
          </label>
        </div>
        {rows.length === 0 ? (
          <p className="empty">No design matches these filters. Choose “All” to see every sheet.</p>
        ) : (
          <ol className="sheets">
            {rows.map((e) => (
              <li key={e.hash}>
                <article className={`sheet ${selected === e.hash ? 'is-selected' : ''}`}>
                  <div className="sheet-draw" dangerouslySetInnerHTML={{ __html: e.side_svg }} />
                  <TraverseStrip
                    terrain={terrain}
                    distance={mission.distance_m}
                    progress={e.result.progress}
                    failX={e.result.fail_x_m}
                    mode={e.result.mode}
                  />
                  <div className="legend">
                    <h2>
                      <button className="sheet-open" onClick={() => setSelected(e.hash)} aria-expanded={selected === e.hash}>
                        {e.label}
                      </button>
                    </h2>
                    <span className={`mode m-${e.result.mode}`}>{MODE_LABEL[e.result.mode]}</span>
                    <dl>
                      <div><dt>score</dt><dd>{fmt(e.result.score, 3)}</dd></div>
                      <div><dt>mass</dt><dd>{kg(e.mass_kg)} kg</dd></div>
                      <div><dt>sols</dt><dd>{fmt(e.result.time_sols, 1)}</dd></div>
                      <div><dt>hash</dt><dd className="code">{short(e.hash)}</dd></div>
                    </dl>
                  </div>
                </article>
              </li>
            ))}
          </ol>
        )}
      </section>
      {sel && <Detail entry={sel} bundle={bundle} onClose={() => setSelected(null)} />}
    </div>
  )
}
