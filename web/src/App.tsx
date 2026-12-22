import { lazy, Suspense, useEffect, useState, type ReactNode } from 'react'
import type { AppData, MissionBundle } from './types'
import Home, { type HomeTab } from './components/Home'
import MissionView, { type MissionTab } from './components/MissionView'
import Logs, { type LogsTab } from './components/Logs'

// subsections reuse the research views; split out of the main bundle
const GalleryView = lazy(() => import('./components/Gallery').then((m) => ({ default: m.GalleryView })))
const RunsView = lazy(() => import('./components/Runs').then((m) => ({ default: m.RunsView })))
const CatalogView = lazy(() => import('./components/CatalogView').then((m) => ({ default: m.CatalogView })))
const RepairsView = lazy(() => import('./components/Repairs').then((m) => ({ default: m.RepairsView })))
const ResultsView = lazy(() => import('./components/Results').then((m) => ({ default: m.ResultsView })))

/* Three views, hash-routed:
 *   #/                     Home (overview)       #/home/results, #/home/catalog
 *   #/mission[/<id>]       Mission: opens the mission's best run (#/mission: the last mission
 *                          viewed, else the best run overall)   #/missions: the picker
 *                          #/mission/<id>/gallery, /repairs, /run/<runId>
 *   #/logs[?filters]       Logs (runs)           #/logs/experiments */

type Theme = 'auto' | 'light' | 'dark'
type Route =
  | { view: 'home'; tab: HomeTab }
  | { view: 'mission'; id: string | null; tab: MissionTab; run: string | null; pick?: boolean }
  | { view: 'logs'; tab: LogsTab; query: string }

// links from before the three-view layout keep working
const LEGACY: Record<string, string> = {
  studio: '#/missions', past: '#/missions', gallery: '#/mission/mars_rocky_v1/gallery', results: '#/home/results',
  runs: '#/logs/experiments', repairs: '#/mission/mars_rocky_v1/repairs', catalog: '#/home/catalog',
}

const parse = (): Route => {
  const raw = location.hash.replace(/^#\/?/, '')
  const [path, query = ''] = raw.split('?')
  const p = path.split('/').filter(Boolean)
  if (p[0] === 'missions') return { view: 'mission', id: null, tab: 'run', run: null, pick: true }
  if (p[0] === 'mission') {
    const tab = (p[2] === 'gallery' || p[2] === 'repairs' ? p[2] : 'run') as MissionTab
    return { view: 'mission', id: p[1] ?? null, tab, run: p[2] === 'run' ? p[3] ?? null : null }
  }
  if (p[0] === 'logs') return { view: 'logs', tab: p[1] === 'experiments' ? 'experiments' : 'runs', query }
  if (p[0] === 'home' && (p[1] === 'results' || p[1] === 'catalog')) return { view: 'home', tab: p[1] }
  return { view: 'home', tab: 'overview' }
}

const NAV: { view: Route['view']; label: string; href: string }[] = [
  { view: 'home', label: 'Home', href: '#/' },
  { view: 'mission', label: 'Mission', href: '#/mission' },
  { view: 'logs', label: 'Logs', href: '#/logs' },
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

let appData: Promise<AppData> | null = null
const loadAppData = (): Promise<AppData> => {
  appData ??= Promise.all([
    load<AppData['missions']>('missions.json'),
    load<AppData['terrain']>('terrain.json'),
    load<AppData['mission']>('mission.json'),
    load<AppData['catalog']>('catalog.json'),
    load<AppData['runs']>('runs.json'),
    load<AppData['repairs']>('repairs.json'),
    load<AppData['results']>('results.json').catch(() => null), // optional: older exports have none
  ]).then(([missions, terrain, mission, catalog, runs, repairs, results]) => ({ missions, terrain, mission, catalog, runs, repairs, results }))
  appData.catch(() => { appData = null })
  return appData
}

const Missing = ({ what, err }: { what: string; err: string }) => (
  <div className="empty" role="alert">
    <p><strong>Couldn’t load {what}.</strong> {err}</p>
    <p>Export it with <code>python scripts/web/export_web.py</code>, then reload.</p>
  </div>
)

export default function App() {
  const [route, setRoute] = useState<Route>(parse)
  const [theme, setTheme] = useState<Theme>(readTheme)
  const [data, setData] = useState<AppData | null>(null)
  const [dataErr, setDataErr] = useState<string | null>(null)
  const [bundle, setBundle] = useState<MissionBundle | null>(null)
  const [bundleErr, setBundleErr] = useState<string | null>(null)

  useEffect(() => {
    const legacy = LEGACY[location.hash.replace(/^#/, '')]
    if (legacy) location.replace(legacy)
    const on = () => {
      setRoute(parse())
      window.scrollTo({ top: 0 })
    }
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])

  // the subsections reuse the exported research data; load it only when one is open
  const needsData = (route.view === 'home' && route.tab !== 'overview') || (route.view === 'mission' && route.tab !== 'run') || (route.view === 'logs' && route.tab === 'experiments')
  useEffect(() => {
    if (!needsData || data) return
    loadAppData().then(setData).catch((e: Error) => setDataErr(e.message))
  }, [needsData, data])

  const galleryId = route.view === 'mission' && route.tab === 'gallery' ? route.id : null
  useEffect(() => {
    if (!galleryId) return
    let live = true
    setBundle(null)
    setBundleErr(null)
    loadBundle(galleryId).then((b) => live && setBundle(b)).catch((e: Error) => live && setBundleErr(e.message))
    return () => { live = false }
  }, [galleryId])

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

  const withData = (what: string, f: (d: AppData) => ReactNode): ReactNode =>
    dataErr ? (
      <Missing what={what} err={dataErr} />
    ) : data ? (
      <Suspense fallback={<p className="loading" aria-live="polite">Loading {what}…</p>}>{f(data)}</Suspense>
    ) : (
      <p className="loading" aria-live="polite">Loading {what}…</p>
    )
  const gallery =
    bundleErr ? <Missing what="this mission’s gallery" err={bundleErr} /> : bundle && data ? <GalleryView key={bundle.mission.id} bundle={bundle} generator={data.missions.generator} /> : <p className="loading" aria-live="polite">Loading the gallery…</p>

  return (
    <div className="app">
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus() }}>Skip to content</a>
      <header className="topbar">
        <a className="wordmark" href="#/">
          <svg viewBox="0 0 32 20" width="32" height="20" aria-hidden="true">
            <path d="M2 14 L10 7 L17 11 L30 3" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="7" cy="17" r="2.4" /><circle cx="16" cy="17" r="2.4" /><circle cx="25" cy="17" r="2.4" />
          </svg>
          <span>BOGIE</span>
        </a>
        <nav aria-label="Primary">
          <ul className="topnav">
            {NAV.map((n) => (
              <li key={n.view}><a href={n.href} aria-current={route.view === n.view ? 'page' : undefined}>{n.label}</a></li>
            ))}
          </ul>
        </nav>
        <label className="theme-pick">
          <span className="visually-hidden">Theme</span>
          <select value={theme} onChange={(e) => setTheme(e.target.value as Theme)} aria-label="Theme">
            <option value="auto">Auto theme</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>
      </header>
      <main className="main" id="main" tabIndex={-1}>
        {route.view === 'home' && (
          <Home tab={route.tab} results={withData('results', (d) => <ResultsView results={d.results} />)} catalog={withData('the catalog', (d) => <CatalogView data={d} />)} />
        )}
        {route.view === 'mission' && (
          <MissionView
            missionId={route.id}
            tab={route.tab}
            runId={route.run}
            pick={!!route.pick}
            gallery={withData('the gallery', () => gallery)}
            repairs={withData('repair cases', (d) => <RepairsView data={d} />)}
          />
        )}
        {route.view === 'logs' && <Logs tab={route.tab} query={route.query} experiments={withData('experiment runs', (d) => <RunsView data={d} />)} />}
      </main>
    </div>
  )
}
