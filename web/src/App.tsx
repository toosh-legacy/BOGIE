import { useEffect, useState } from 'react'
import type { AppData } from './types'
import { GalleryView } from './components/Gallery'
import { RunsView } from './components/Runs'
import { CatalogView } from './components/CatalogView'
import { RepairsView } from './components/Repairs'

type View = 'gallery' | 'runs' | 'repairs' | 'catalog'
type Theme = 'auto' | 'light' | 'dark'

const VIEWS: { id: View; label: string; icon: string }[] = [
  { id: 'gallery', label: 'Gallery', icon: 'M3 4h7v6H3zM14 4h7v6h-7zM3 14h7v6H3zM14 14h7v6h-7z' },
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

const readView = (): View => {
  const h = location.hash.replace('#', '') as View
  return VIEWS.some((v) => v.id === h) ? h : 'gallery'
}

export default function App() {
  const [data, setData] = useState<AppData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<View>(readView)
  const [theme, setTheme] = useState<Theme>(readTheme)

  useEffect(() => {
    Promise.all([
      load<AppData['gallery']>('gallery.json'),
      load<AppData['terrain']>('terrain.json'),
      load<AppData['mission']>('mission.json'),
      load<AppData['catalog']>('catalog.json'),
      load<AppData['runs']>('runs.json'),
      load<AppData['repairs']>('repairs.json'),
    ])
      .then(([gallery, terrain, mission, catalog, runs, repairs]) => setData({ gallery, terrain, mission, catalog, runs, repairs }))
      .catch((e: Error) => setError(e.message))
  }, [])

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
          <dl className="prov">
            <div><dt>Mission</dt><dd>{data.mission.name}</dd></div>
            <div><dt>Terrain seed</dt><dd>{data.gallery.terrain_seed}</dd></div>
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
          Simulator limits: no terramechanics, no dust storms, rigid body, no wheel wear. Scores are model outputs, not flight data.
        </p>
      </nav>
      <main className="main">
        {error && (
          <div className="empty" role="alert">
            <p><strong>Couldn't load run data.</strong> {error}</p>
            <p>Export it with <code>python scripts/export_web.py</code>, then reload.</p>
          </div>
        )}
        {!data && !error && <p className="loading" aria-live="polite">Loading traverse data…</p>}
        {data && view === 'gallery' && <GalleryView data={data} />}
        {data && view === 'runs' && <RunsView data={data} />}
        {data && view === 'repairs' && <RepairsView data={data} />}
        {data && view === 'catalog' && <CatalogView data={data} />}
      </main>
    </div>
  )
}
