import { useState } from 'react'
import type { AppData, RunBlock, RunWinner } from '../types'
import { MODE_LABEL, fmt, short } from '../format'

function Dumbbell({ w, lo, hi }: { w: RunWinner; lo: number; hi: number }) {
  const X = (v: number) => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100
  const p = X(w.predicted)
  const t = X(w.true)
  const mirage = w.predicted - w.true > 0.05
  return (
    <div className="dumbbell" aria-hidden="true">
      <span className={`db-gap ${mirage ? 'mirage' : ''}`} style={{ left: `${Math.min(p, t)}%`, width: `${Math.abs(p - t)}%` }} />
      <span className="db-pred" style={{ left: `${p}%` }} />
      <span className={`db-true m-${w.mode}`} style={{ left: `${t}%` }} />
    </div>
  )
}

function RunColumn({ title, sub, run, lo, hi }: { title: string; sub: string; run: RunBlock; lo: number; hi: number }) {
  const rep = run.surrogate_report
  const ok = run.winners.filter((w) => w.mode === 'SUCCESS').length
  const gap = run.winners.reduce((s, w) => s + (w.predicted - w.true), 0) / run.winners.length
  return (
    <section className="run" aria-label={title}>
      <header>
        <h2>{title}</h2>
        <p className="muted">{sub}</p>
      </header>
      <dl className="run-stats">
        <div><dt>Winners completed</dt><dd>{ok} / {run.winners.length}</dd></div>
        <div><dt>Mean gap, predicted − true</dt><dd>{gap >= 0 ? '+' : ''}{fmt(gap, 4)}</dd></div>
        <div><dt>Surrogate error, random held-out</dt><dd>MAE {fmt(rep.mae, 3)} <span className="muted">vs {fmt(rep.baseline_mae, 3)} mean-guess</span></dd></div>
        <div><dt>Truth inside 2σ</dt><dd>{Math.round(rep.coverage_2sigma * 100)}%</dd></div>
        <div><dt>Simulator budget</dt><dd>{run.sim_budget}</dd></div>
        <div><dt>Model</dt><dd className="code">{run.model_version}</dd></div>
      </dl>
      <ol className="winners">
        {run.winners.map((w, i) => (
          <li key={w.hash + i}>
            <span className="rank">{i + 1}</span>
            <span className="code">{short(w.hash)}</span>
            <Dumbbell w={w} lo={lo} hi={hi} />
            <span className="vals">
              <span className="pred">pred {fmt(w.predicted, 3)}</span>
              <span>true {fmt(w.true, 3)}</span>
            </span>
            <span className={`mode m-${w.mode}`}>{MODE_LABEL[w.mode]}</span>
          </li>
        ))}
      </ol>
      {run.rounds.length > 0 && (
        <table className="rounds">
          <caption>Closed-loop rounds: candidates checked in the simulator, then retrained</caption>
          <thead>
            <tr><th scope="col">Round</th><th scope="col" className="num">Checked</th><th scope="col" className="num">Error on checked</th><th scope="col" className="num">Completed</th><th scope="col" className="num">Best true so far</th></tr>
          </thead>
          <tbody>
            {run.rounds.map((r) => (
              <tr key={r.round}>
                <td>{r.round + 1}</td>
                <td className="num">{r.validated}</td>
                <td className="num">{fmt(r.mae_on_validated, 4)}</td>
                <td className="num">{Math.round(r.validated_success_rate * 100)}%</td>
                <td className="num">{fmt(r.best_true_so_far, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

export function RunsView({ data }: { data: AppData }) {
  const [i, setI] = useState(0)
  const runs = data.runs
  if (!runs.length) {
    return (
      <section className="work">
        <header className="work-head"><h1>Runs</h1></header>
        <div className="empty">
          <p><strong>No headline run exported yet.</strong></p>
          <p>Run <code>python scripts/headline.py</code>, then <code>python scripts/export_web.py</code>. This view shows only recorded simulator results.</p>
        </div>
      </section>
    )
  }
  const h = runs[Math.min(i, runs.length - 1)]
  const all = [...(h.run_a?.winners ?? []), ...(h.run_b?.winners ?? [])].flatMap((w) => [w.predicted, w.true])
  const lo = Math.max(0, Math.min(...all) - 0.01)
  const hi = Math.min(1, Math.max(...all) + 0.002)
  const s = h.summary
  return (
    <section className="work" aria-labelledby="runs-h">
      <header className="work-head">
        <div>
          <h1 id="runs-h">Trust the surrogate, or check it?</h1>
          <p className="lede">
            Both runs spent {String(s.budget_each)} simulator calls. Run A trained once on random designs and let the search
            trust its predictions. Run B checked its best candidates in the simulator every round and penalised uncertain
            ones. Hollow dashed marks are predictions; solid marks are what the simulator measured.
          </p>
        </div>
        {runs.length > 1 && (
          <label className="field">
            <span>Experiment</span>
            <select value={i} onChange={(e) => setI(Number(e.target.value))}>
              {runs.map((r, k) => <option key={r.file} value={k}>{r.file}</option>)}
            </select>
          </label>
        )}
      </header>
      <p className="finding">
        Winners' mean true score: Run A {fmt(Number(s.a_true_mean), 4)}, Run B {fmt(Number(s.b_true_mean), 4)}.
        Mean overprediction: A {fmt(Number(s.a_gap), 4)}, B {fmt(Number(s.b_gap), 4)}.{' '}
        {Number(s.a_gap) < 0.05
          ? 'In this run the naive winners did not collapse: the surrogate was optimistic only by a small margin.'
          : 'The naive winners collapsed: the surrogate promised far more than the simulator delivered.'}
      </p>
      <div className="axis-note">
        Scale {fmt(lo, 3)} to {fmt(hi, 3)}, zoomed to the winners. <span className="key pred-key" /> predicted <span className="key true-key" /> simulated
      </div>
      <div className="runs-grid">
        {h.run_a && <RunColumn title="Run A · naive" sub="GA on the surrogate's mean prediction" run={h.run_a} lo={lo} hi={hi} />}
        {h.run_b && <RunColumn title="Run B · closed loop" sub="Validate, retrain, penalise disagreement" run={h.run_b} lo={lo} hi={hi} />}
      </div>
    </section>
  )
}
