import { lazy, Suspense, useEffect, useState, type ReactNode } from 'react'
import type { StudioDrive, StudioStep } from '../types'
import { shortName } from '../format'
import { getDrive, getMissions, getRun, listRuns, type RunDetail, type RunEntry } from '../runs'

/* Home: what BOGIE does, the loop, a small looping example drive, and two subsections
 * (headline results, the parts catalog). */

const StudioDrive3D = lazy(() => import('./StudioDrive3D'))
export type HomeTab = 'overview' | 'results' | 'catalog'

const STEPS: { h: string; p: string }[] = [
  { h: 'Random start', p: 'Pick a mission. The first rover is a random valid combination of parts from the catalog: chassis, wheels, motors, battery, power and eight more slots.' },
  { h: 'Surrogate vs critic', p: 'Two proposers each suggest one to three part swaps. The surrogate is a trained network that searches combinations of swaps; the critic diagnoses where and why the rover failed and fixes coupled parts together when single fixes stall.' },
  { h: 'Simulate and watch', p: 'Both rovers drive the whole route in the fast simulator on three terrain seeds, then the hardest stretch in MuJoCo, which you watch in 3D.' },
  { h: 'Keep the better one', p: 'The better rover is kept if it improves the score. Up to 10 rounds, or fewer when neither proposer can improve a rover that already finishes.' },
]

function Example() {
  const [run, setRun] = useState<RunDetail | null>(null)
  const [entry, setEntry] = useState<{ e: RunEntry; idx: number } | null>(null)
  const [drive, setDrive] = useState<StudioDrive | null>(null)
  const [loop, setLoop] = useState(0)

  useEffect(() => {
    let ok = true
    Promise.all([listRuns({}, false), getMissions(false).catch(() => [])])
      .then(([l, ms]) => {
        // show the most terrain: among runs that clearly improved, the mission with the most hazard coverage (rocks, slopes, sand)
        const rich = (id: string) => (ms.find((m) => m.id === id)?.suspects ?? []).filter((s) => s.share < 0.99).reduce((a, s) => a + s.share, 0)
        const gain = (r: (typeof l.runs)[number]) => (r.best_score ?? 0) - (r.start_score ?? 0)
        const r = [...l.runs].sort((a, b) => Number(gain(b) > 0.3) - Number(gain(a) > 0.3) || rich(b.mission) - rich(a.mission) || gain(b) - gain(a))[0]
        return r ? getRun(r.id, false) : null
      })
      .then((r) => {
        if (!ok || !r) return
        const kept = r.iterations.flatMap((it) => it.entries.filter((e) => e.kept && e.has_drive).map((e) => ({ e, idx: it.idx })))
        const pick = kept[kept.length - 1]
        if (!pick) return
        setRun(r)
        setEntry(pick)
        return getDrive(r.id, pick.idx, pick.e.role, false).then((d) => ok && setDrive(d))
      })
      .catch(() => {})
    return () => { ok = false }
  }, [])

  if (!run?.header || !entry || !drive) return <div className="home-ex sd3-ph">An example drive appears here once runs are exported (<code>python scripts/web/seed_runs.py</code>).</div>
  const step = { ...entry.e, index: entry.idx } as unknown as StudioStep
  return (
    <figure className="home-ex">
      <Suspense fallback={<div className="sd3-ph">Loading 3D view…</div>}>
        <StudioDrive3D key={loop} compact drive={drive} geometry={entry.e.geometry} route={run.header.route} step={step} autoplay speed={4} onSpeed={() => {}} onEnd={() => window.setTimeout(() => setLoop((n) => n + 1), 1200)} />
      </Suspense>
      <figcaption className="fine">
        Example: {shortName(run.header.mission.name)}, the rover kept after iteration {entry.idx}, driving the route’s hardest {run.header.route.window.length_m} m in MuJoCo.{' '}
        <a href={`#/mission/${run.mission}/run/${run.id}`}>Open this run</a>
      </figcaption>
    </figure>
  )
}

export default function Home({ tab, results, catalog }: { tab: HomeTab; results: ReactNode; catalog: ReactNode }) {
  return (
    <section className="work home">
      <nav className="subnav" aria-label="Home sections">
        <a href="#/" aria-current={tab === 'overview' ? 'page' : undefined}>Overview</a>
        <a href="#/home/results" aria-current={tab === 'results' ? 'page' : undefined}>Results</a>
        <a href="#/home/catalog" aria-current={tab === 'catalog' ? 'page' : undefined}>Parts catalog</a>
      </nav>
      {tab === 'results' && <div className="subview">{results}</div>}
      {tab === 'catalog' && <div className="subview">{catalog}</div>}
      {tab === 'overview' && (
        <>
          <div className="hero">
            <div className="hero-t">
              <h1>Design a planetary rover a few parts at a time, and watch each choice drive.</h1>
              <p className="lede">
                BOGIE starts from a random rover on a real mission route, then lets a trained surrogate network and a diagnosis-driven critic
                each propose one to three part swaps. Both rovers are simulated, the better one is kept, and every drive is animated.
              </p>
              <p className="hero-a">
                <a className="btn btn-primary" href="#/missions">Get started</a>
                <a className="btn" href="#/logs">Browse the logs</a>
              </p>
            </div>
            <Example />
          </div>

          <h2 className="h-sub">How a run works</h2>
          <ol className="how">
            {STEPS.map((s, i) => (
              <li key={s.h}><span className="how-n">{i + 1}</span><h3>{s.h}</h3><p>{s.p}</p></li>
            ))}
          </ol>

          <h2 className="h-sub">What it runs on</h2>
          <dl className="under">
            <div><dt>Terrain</dt><dd>14 missions on Mars, the Moon, Europa, Titan and Earth. Jezero and Gale follow the real Perseverance and Curiosity routes over HiRISE elevation models; the rest are modelled from published rock, slope and soil statistics.</dd></div>
            <div><dt>Physics</dt><dd>A fast simulator covers the whole route: terramechanics, energy, heat, radiation and comms. MuJoCo drives an articulated rocker-bogie over the hardest stretch for the animation.</dd></div>
            <div><dt>CAD and learning</dt><dd>Designs are built as OpenCascade solids and checked for fit. The surrogate is trained on 660k simulations and reports a 90% interval; nothing is kept without simulating it.</dd></div>
          </dl>
          <p className="fine">Scores come from simulation models, not flight data. Results and the parts catalog are under the tabs above.</p>
        </>
      )}
    </section>
  )
}
