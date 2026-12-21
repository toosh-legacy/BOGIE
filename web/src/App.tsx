import { useEffect, useState } from 'react'
import type { AppData, MissionBundle } from './types'
import { GalleryView } from './components/Gallery'
import { shortName } from './format'
import { RunsView } from './components/Runs'
import { CatalogView } from './components/CatalogView'
import { RepairsView } from './components/Repairs'
import { ResultsView } from './components/Results'
import Studio from './components/Studio'
import PastMissions from './components/PastMissions'

type View = 'studio' | 'past' | 'gallery' | 'results' | 'runs' | 'repairs' | 'catalog'
type Theme = 'auto' | 'light' | 'dark'

/** Primary views: the current mission's Design Studio and the past-missions list. */
const PRIMARY: { id: View; label: string; icon: string }[] = [
  { id: 'studio', label: 'Design Studio', icon: 'M3 17l5-6 4 3 5-7 4 4M3 21h18' },
  { id: 'past', label: 'Past missions', icon: 'M4 6h16M4 12h16M4 18h10' },
]

/** Secondary views, kept compact under "More". */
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
  return [...PRIMARY, ...VIEWS].some((v) => v.id === h) ? h : 'studio'
}

const NavLink = ({ v, view, onGo }: { v: { id: View; label: string; icon: string }; view: View; onGo: (v: View) => void }) => (
  <li>
    <a href={`#${v.id}`} aria-current={view === v.id ? 'page' : undefined} onClick={() => onGo(v.id)}>
      <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
        <path d={v.icon} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      {v.label}
    </a>
  </li>
)

export default function App() {
  const [missions, setMissions] = useState<AppData['missions'] | null>(null)
  const [data, setData] = useState<AppData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<View>(readView)
  const [theme, setTheme] = useState<Theme>(readTheme)
  const [missionId, setMissionId] = useState<string>(readMission)
  const [bundle, setBundle] = useState<MissionBundle | null>(null)
  const [bundleError, setBundleError] = useState<string | null>(null)

  useEffect(() => {
    // the mission list is all the landing view needs; everything else loads behind it
    const ms = load<AppData['missions']>('missions.json')
    ms.then(setMissions).catch((e: Error) => setError(e.message))
    Promise.all([
      ms,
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
  const known = missions?.missions.some((m) => m.id === missionId)
  const activeId = missions && !known ? missions.missions[0]?.id ?? missionId : missionId
  const names = Object.fromEntries((missions?.missions ?? []).map((m) => [m.id, m.name]))
  const go = (v: View) => setView(v)
  const pickMission = (id: string) => {
    setMissionId(id)
    setView('studio')
    location.hash = 'studio'
  }

  useEffect(() => {
    if (!data || view !== 'gallery') return
    let live = true
    setBundleError(null)
    loadBundle(activeId)
      .then((b) => live && setBundle(b))
      .catch((e: Error) => live && setBundleError(e.message))
    return () => {
      live = false
    }
  }, [data, activeId, view])

  useEffect(() => {
    try {
      localStorage.setItem('bogie-mission', activeId)
    } catch {
      /* storage unavailable */
    }
  }, [activeId])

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
        <a className="wordmark" href="#studio" onClick={() => setView('studio')}>
          <svg viewBox="0 0 32 20" width="32" height="20" aria-hidden="true">
            <path d="M2 14 L10 7 L17 11 L30 3" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="7" cy="17" r="2.4" /><circle cx="16" cy="17" r="2.4" /><circle cx="25" cy="17" r="2.4" />
          </svg>
          <span>BOGIE</span>
        </a>
        {missions && (
          <label className="field mission-pick current-mission">
            <span>Current mission</span>
            <select value={activeId} onChange={(e) => setMissionId(e.target.value)}>
              {missions.missions.map((m) => (
                <option key={m.id} value={m.id}>{shortName(m.name)}</option>
              ))}
            </select>
          </label>
        )}
        <ul className="nav">
          {PRIMARY.map((v) => <NavLink key={v.id} v={v} view={view} onGo={go} />)}
        </ul>
        <div className="nav-more">
          <span className="nav-more-h">More</span>
          <ul className="nav nav-sub">
            {VIEWS.map((v) => <NavLink key={v.id} v={v} view={view} onGo={go} />)}
          </ul>
        </div>
        {data && (
          <dl className="prov">
            <div><dt>Terrain seed</dt><dd>{data.missions.seed}</dd></div>
            <div><dt>Catalog</dt><dd className="code">{data.catalog.version}</dd></div>
          </dl>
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
        {missions && view === 'studio' && <Studio missionId={activeId} missionNames={names} onMission={pickMission} />}
        {missions && view === 'past' && <PastMissions current={activeId} onPick={pickMission} />}
        {!data && !error && view !== 'studio' && view !== 'past' && <p className="loading" aria-live="polite">Loading traverse data…</p>}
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
