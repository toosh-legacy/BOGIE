import { useMemo, useState } from 'react'
import type { AppData, CompareSummary, Experiment, RunBlock, RunWinner } from '../types'
import { MODE_LABEL, fmt, short } from '../format'

const TIE = 0.002
const tally = (exps: Experiment[]) => {
  const d = exps.map((e) => e.summary.b_true_mean - e.summary.a_true_mean)
  return { b: d.filter((x) => x > TIE).length, a: d.filter((x) => x < -TIE).length, n: d.length }
}

const BUDGET_LABEL: Record<string, string> = { small: 'Small budget', default: 'Default budget' }

/** Range covering every value, padded, so close scores do not collapse onto one point. */
function range(vals: number[]): [number, number] {
  const lo = Math.min(...vals)
  const hi = Math.max(...vals)
  const pad = Math.max((hi - lo) * 0.08, 0.002)
  return [Math.max(0, lo - pad), Math.min(1, hi + pad)]
}

function Dumbbell({ pred, real, failed, lo, hi }: { pred: number; real: number; failed?: boolean; lo: number; hi: number }) {
  const X = (v: number) => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100
  const p = X(pred)
  const t = X(real)
  return (
    <div className="dumbbell" aria-hidden="true">
      <span className={`db-gap ${pred - real > 0.05 ? 'mirage' : ''}`} style={{ left: `${Math.min(p, t)}%`, width: `${Math.abs(p - t)}%` }} />
      <span className="db-pred" style={{ left: `${p}%` }} />
      <span className={`db-true ${failed ? 'failed' : ''}`} style={{ left: `${t}%` }} />
    </div>
  )
}

function Scale({ lo, hi }: { lo: number; hi: number }) {
  return (
    <div className="scale" aria-hidden="true">
      <span>{fmt(lo, 3)}</span>
      <span>{fmt((lo + hi) / 2, 3)}</span>
      <span>{fmt(hi, 3)}</span>
    </div>
  )
}

function PairRows({ s, lo, hi }: { s: CompareSummary; lo: number; hi: number }) {
  return (
    <>
      {(['a', 'b'] as const).map((k) => {
        const pred = k === 'a' ? s.a_pred_mean : s.b_pred_mean
        const real = k === 'a' ? s.a_true_mean : s.b_true_mean
        return (
          <div className="pair-row" key={k}>
            <span className="who">{k === 'a' ? 'A naive' : 'B closed loop'}</span>
            <Dumbbell pred={pred} real={real} lo={lo} hi={hi} />
            <span className="vals">
              <span className="pred">pred {fmt(pred, 3)}</span>
              <span>true {fmt(real, 3)}</span>
            </span>
          </div>
        )
      })}
    </>
  )
}

function BudgetBlock({ budget, pooled, exps }: { budget: string; pooled: CompareSummary & { seeds: number[] }; exps: Experiment[] }) {
  const [lo, hi] = range(exps.flatMap((e) => [e.summary.a_pred_mean, e.summary.a_true_mean, e.summary.b_pred_mean, e.summary.b_true_mean]))
  const t = tally(exps)
  return (
    <section className="run budget" aria-label={`${BUDGET_LABEL[budget] ?? budget}, ${pooled.budget_each} simulator calls`}>
      <header>
        <h2>{pooled.budget_each} simulator calls each</h2>
        <p className="muted">
          {BUDGET_LABEL[budget] ?? budget} · {t.n} seeds · B ahead on {t.b}, A ahead on {t.a}, {t.n - t.a - t.b} within {TIE}
        </p>
      </header>
      <div className="pooled">
        <h3>Pooled over seeds</h3>
        <PairRows s={pooled} lo={lo} hi={hi} />
      </div>
      {exps.map((e) => (
        <div className="pooled" key={e.seed}>
          <h3>Seed {e.seed}</h3>
          <PairRows s={e.summary} lo={lo} hi={hi} />
        </div>
      ))}
      <Scale lo={lo} hi={hi} />
    </section>
  )
}

function WinnerColumn({ title, run, lo, hi }: { title: string; run: RunBlock; lo: number; hi: number }) {
  const rep = run.surrogate_report
  const ok = run.winners.filter((w: RunWinner) => w.mode === 'SUCCESS').length
  const gap = run.winners.reduce((s, w) => s + (w.predicted - w.true), 0) / run.winners.length
  return (
    <section className="run" aria-label={title}>
      <header><h2>{title}</h2></header>
      <dl className="run-stats">
        <div><dt>Winners completed</dt><dd>{ok} / {run.winners.length}</dd></div>
        <div><dt>Mean gap, predicted − true</dt><dd>{gap >= 0 ? '+' : ''}{fmt(gap, 3)}</dd></div>
        <div><dt>Surrogate error, random held-out</dt><dd>MAE {fmt(rep.mae, 3)} <span className="muted">vs {fmt(rep.baseline_mae, 3)} mean-guess</span></dd></div>
        <div><dt>Truth inside 2<span className="nc">σ</span></dt><dd>{Math.round(rep.coverage_2sigma * 100)}%</dd></div>
      </dl>
      <ol className="winners">
        {run.winners.map((w, i) => (
          <li key={w.hash + i}>
            <span className="rank">{i + 1}</span>
            <span className="code">{short(w.hash)}</span>
            <Dumbbell pred={w.predicted} real={w.true} failed={w.mode !== 'SUCCESS'} lo={lo} hi={hi} />
            <span className="vals">
              <span className="pred">pred {fmt(w.predicted, 3)}</span>
              <span>true {fmt(w.true, 3)}</span>
            </span>
            {w.mode !== 'SUCCESS' && <span className={`mode m-${w.mode}`}>{MODE_LABEL[w.mode]}</span>}
          </li>
        ))}
      </ol>
      <Scale lo={lo} hi={hi} />
      {run.rounds.length > 0 && (
        <table className="rounds">
          <caption>Closed-loop rounds: candidates checked in the simulator, then retrained</caption>
          <thead>
            <tr><th scope="col">Round</th><th scope="col" className="num">Checked</th><th scope="col" className="num">Error on checked</th><th scope="col" className="num">Best true so far</th></tr>
          </thead>
          <tbody>
            {run.rounds.map((r) => (
              <tr key={r.round}>
                <td>{r.round + 1}</td>
                <td className="num">{r.validated}</td>
                <td className="num">{fmt(r.mae_on_validated, 3)}</td>
                <td className="num">{fmt(r.best_true_so_far, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

export function RunsView({ data }: { data: AppData }) {
  const { pooled, experiments } = data.runs
  const budgets = Object.keys(pooled).filter((b) => experiments.some((e) => e.budget === b))
  const [pick, setPick] = useState(() => (experiments[0] ? `${experiments[0].budget}:${experiments[0].seed}` : ''))
  const exp = useMemo(() => experiments.find((e) => `${e.budget}:${e.seed}` === pick), [experiments, pick])

  if (!budgets.length) {
    return (
      <section className="work">
        <header className="work-head"><h1>Runs</h1></header>
        <div className="empty">
          <p><strong>No budget sweep exported yet.</strong></p>
          <p>Run the sweep, then <code>python scripts/web/export_web.py</code>. This view shows only recorded simulator results.</p>
        </div>
      </section>
    )
  }

  const sorted = [...budgets].sort((x, y) => pooled[x].budget_each - pooled[y].budget_each)
  const finding = sorted.map((b) => {
    const p = pooled[b]
    const exps = experiments.filter((e) => e.budget === b)
    const t = tally(exps)
    const head =
      t.b === t.n
        ? `At ${p.budget_each} simulator calls the closed loop won on every seed.`
        : t.a === t.n
          ? `At ${p.budget_each} simulator calls the naive run won on every seed.`
          : `At ${p.budget_each} simulator calls neither run had a consistent edge: B ahead on ${t.b} seed${t.b === 1 ? '' : 's'}, A ahead on ${t.a}, ${t.n - t.a - t.b} within ${TIE}.`
    return `${head} Naive A predicted ${fmt(p.a_pred_mean, 3)} and measured ${fmt(p.a_true_mean, 3)}; closed-loop B predicted ${fmt(p.b_pred_mean, 3)} and measured ${fmt(p.b_true_mean, 3)}.`
  })

  const all = exp ? [...exp.run_a.winners, ...exp.run_b.winners].flatMap((w) => [w.predicted, w.true]) : [0, 1]
  const [lo, hi] = range(all)

  return (
    <section className="work" aria-labelledby="runs-h">
      <header className="work-head">
        <div>
          <h1 id="runs-h">Trust the surrogate, or check it?</h1>
          <p className="lede">
            Run A trains once on random designs and lets the search trust the surrogate. Run B checks its best candidates in
            the simulator each round, retrains, and penalises uncertain ones. Both runs get the same number of simulator calls.
            Hollow dashed marks are predictions; solid marks are what the simulator measured.
          </p>
        </div>
      </header>
      <div className="finding">
        {finding.map((f, i) => <p key={i}>{f}</p>)}
      </div>
      <div className="axis-note">
        Each panel's axis is zoomed to its own data. <span className="key pred-key" /> predicted <span className="key true-key" /> simulated
        <span className="key gap-key" /> overprediction above 0.05
      </div>
      <div className="runs-grid">
        {sorted.map((b) => (
          <BudgetBlock key={b} budget={b} pooled={pooled[b]} exps={experiments.filter((e) => e.budget === b)} />
        ))}
      </div>

      <div className="subhead">
        <h2>Winners of one run pair</h2>
        <label className="field">
          <span>Budget and seed</span>
          <select value={pick} onChange={(e) => setPick(e.target.value)}>
            {sorted.map((b) => (
              <optgroup key={b} label={`${pooled[b].budget_each} simulator calls`}>
                {experiments.filter((e) => e.budget === b).map((e) => (
                  <option key={e.seed} value={`${b}:${e.seed}`}>{pooled[b].budget_each} calls, seed {e.seed}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </div>
      {exp && (
        <div className="runs-grid">
          <WinnerColumn title="Run A · naive" run={exp.run_a} lo={lo} hi={hi} />
          <WinnerColumn title="Run B · closed loop" run={exp.run_b} lo={lo} hi={hi} />
        </div>
      )}
    </section>
  )
}
