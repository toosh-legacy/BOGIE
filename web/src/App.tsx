import { useEffect, useState } from 'react'
import type { AppData, MissionBundle } from './types'
import { GalleryView } from './components/Gallery'
import { shortName } from './format'
import { RunsView } from './components/Runs'
import { CatalogView } from './components/CatalogView'
import { RepairsView } from './components/Repairs'
import { ResultsView } from './components/Results'

type View = 'gallery' | 'results' | 'runs' | 'repairs' | 'catalog'
type Theme = 'auto' | 'light' | 'dark'

const VIEWS: { id: View; label: string; icon: string }[] = [
  { id: 'gallery', label: 'Gallery', icon: 'M3 4h7v6H3zM14 4h7v6h-7zM3 14h7v6H3zM14 14h7v6h-7z' },
  { id: 'results', label: 'Results', icon: 'M4 20V4M4 20h16M8 16v-5M12 16V8M16 16v-3' },
  { id: 'runs', label: 'Runs', icon: 'M4 19 L9 12 L13 15 L20 6 M16 6h4v4' },
  { id: 'repairs', label: 'Repairs', icon: 'M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z' },
  { id: 'catalog', label: 'Catalog', icon: 'M5 5h14M5 10h14M5 15h14M5 20h9' },
]

const load = async <T,>(f: string): Promise<T> => {
  const r = await fetch(`./data/${f}`)
  if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`)
  return r.json() as Promise<T>
}

const readTheme = (): Theme => {
  try {
    return (localStorage.getItem('bogie-theme') as Theme) || 'auto'
  } catch {
    return 'auto'
  }
}

const readMission = (): string => {
  try {
    return localStorage.getItem('bogie-mission') || 'mars_rocky_v1'
  } catch {
    return 'mars_rocky_v1'
  }
}

const bundles = new Map<string, Promise<MissionBundle>>()
const loadBundle = (id: string): Promise<MissionBundle> => {
  let p = bundles.get(id)
  if (!p) {
    p = Promise.all([
      load<MissionBundle['mission']>(`missions/${id}/mission.json`),
      load<MissionBundle['terrain']>(`missions/${id}/terrain.json`),
      load<MissionBundle['gallery']>(`missions/${id}/gallery.json`),
    ]).then(([mission, terrain, gallery]) => ({ mission, terrain, gallery }))
    p.catch(() => bundles.delete(id))
    bundles.set(id, p)
  }
  return p
}

const readView = (): View => {
  const h = location.hash.replace('#', '') as View
  return VIEWS.some((v) => v.id === h) ? h : 'gallery'
}

export default function App() {
  const [data, setData] = useState<AppData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<View>(readView)
  const [theme, setTheme] = useState<Theme>(readTheme)
  const [missionId, setMissionId] = useState<string>(readMission)
  const [bundle, setBundle] = useState<MissionBundle | null>(null)
  const [bundleError, setBundleError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([
      load<AppData['missions']>('missions.json'),
      load<AppData['terrain']>('terrain.json'),
      load<AppData['mission']>('mission.json'),
      load<AppData['catalog']>('catalog.json'),
      load<AppData['runs']>('runs.json'),
      load<AppData['repairs']>('repairs.json'),
      load<AppData['results']>('results.json').catch(() => null), // optional: older exports have none
    ])
      .then(([missions, terrain, mission, catalog, runs, repairs, results]) =>
        setData({ missions, terrain, mission, catalog, runs, repairs, results }),
      )
      .catch((e: Error) => setError(e.message))
  }, [])

  // Fall back to the first exported mission if the remembered one is gone.
  const known = data?.missions.missions.some((m) => m.id === missionId)
  const activeId = data && !known ? data.missions.missions[0]?.id ?? missionId : missionId

  useEffect(() => {
    if (!data) return
    let live = true
    setBundleError(null)
    loadBundle(activeId)
      .then((b) => live && setBundle(b))
      .catch((e: Error) => live && setBundleError(e.message))
    try {
      localStorage.setItem('bogie-mission', activeId)
    } catch {
      /* storage unavailable */
    }
    return () => {
      live = false
    }
  }, [data, activeId])

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'auto') root.removeAttribute('data-theme')
    else root.setAttribute('data-theme', theme)
    try {
      localStorage.setItem('bogie-theme', theme)
    } catch {
      /* storage unavailable: theme still applies for this visit */
    }
  }, [theme])

  useEffect(() => {
    const on = () => setView(readView())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])

  return (
    <div className="shell">
      <nav className="rail" aria-label="Primary">
        <a className="wordmark" href="#gallery" onClick={() => setView('gallery')}>
          <svg viewBox="0 0 32 20" width="32" height="20" aria-hidden="true">
            <path d="M2 14 L10 7 L17 11 L30 3" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="7" cy="17" r="2.4" /><circle cx="16" cy="17" r="2.4" /><circle cx="25" cy="17" r="2.4" />
          </svg>
          <span>BOGIE</span>
        </a>
        <ul className="nav">
          {VIEWS.map((v) => (
            <li key={v.id}>
              <a href={`#${v.id}`} aria-current={view === v.id ? 'page' : undefined} onClick={() => setView(v.id)}>
                <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
                  <path d={v.icon} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                {v.label}
              </a>
            </li>
          ))}
        </ul>
        {data && (
          <div className="prov">
            <label className="field mission-pick">
              <span>Mission</span>
              <select value={activeId} onChange={(e) => setMissionId(e.target.value)}>
                {data.missions.missions.map((m) => (
                  <option key={m.id} value={m.id}>{shortName(m.name)}</option>
                ))}
              </select>
            </label>
            <dl>
              <div><dt>Terrain seed</dt><dd>{data.missions.seed}</dd></div>
              <div><dt>Catalog</dt><dd className="code">{data.catalog.version}</dd></div>
            </dl>
          </div>
        )}
        <label className="field theme">
          <span>Theme</span>
          <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
            <option value="auto">Match system</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>
        <p className="limits">
          Simulator limits: a 2-D traverse profile with lumped physics; weather and wear are statistical models. Scores are model outputs, not flight data.
        </p>
      </nav>
      <main className="main">
        {error && (
          <div className="empty" role="alert">
            <p><strong>Couldn't load run data.</strong> {error}</p>
            <p>Export it with <code>python scripts/web/export_web.py</code>, then reload.</p>
          </div>
        )}
        {!data && !error && <p className="loading" aria-live="polite">Loading traverse data…</p>}
        {data && view === 'gallery' && bundleError && (
          <div className="empty" role="alert">
            <p><strong>Couldn't load this mission.</strong> {bundleError}</p>
            <p>Export it with <code>python scripts/web/export_web.py</code>, then reload.</p>
          </div>
        )}
        {data && view === 'gallery' && !bundleError && !bundle && <p className="loading" aria-live="polite">Loading mission…</p>}
        {data && view === 'gallery' && !bundleError && bundle && <GalleryView key={bundle.mission.id} bundle={bundle} generator={data.missions.generator} />}
        {data && view === 'results' && <ResultsView results={data.results} />}
        {data && view === 'runs' && <RunsView data={data} />}
        {data && view === 'repairs' && <RepairsView data={data} />}
        {data && view === 'catalog' && <CatalogView data={data} />}
      </main>
    </div>
  )
}
