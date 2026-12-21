import type { ReactNode } from 'react'
import type { Results } from '../types'

/* Headline numbers from runs/summaries/*.json (exported as data/results.json).
 * Charts are plain SVG in the drawing style: ink axes, rule gridlines, two
 * series told apart by colour AND marker shape, direct value labels. */

const mname = (id: string) => id.replace(/_v\d+$/, '').replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase())
const pct = (v: number) => `${Math.round(v * 100)}%`
const f2 = (v: number) => v.toFixed(2)
const f3 = (v: number) => v.toFixed(3)

const METHOD: Record<string, string> = {
  random: 'Random valid',
  'random+surrogate': 'Random + surrogate filter',
  ga: 'Genetic algorithm',
  cvae: 'CVAE samples',
  'cvae+surrogate': 'CVAE + surrogate filter',
  'cvae+surrogate_lb': 'CVAE + conformal lower bound',
  cvae_latent_opt: 'CVAE latent search',
  cvae_novel_wheel: 'CVAE, novel wheels',
  cvae_aug: 'CVAE (augmented)',
  'cvae_aug+surrogate_lb': 'CVAE aug + lower bound',
  cvae_aug_latent_opt: 'CVAE aug latent search',
  fewshot_50: 'Few-shot, 50 sims',
  fewshot_100: 'Few-shot, 100 sims',
}
const CAL: Record<string, string> = {
  '2sigma': 'Ensemble ±2σ',
  'gauss_0.1': 'Gaussian 90%',
  'split_0.1': 'Split conformal',
  'normalized_0.1': 'Normalized conformal',
  'mondrian_0.1': 'Mondrian conformal',
}

type Cls = 'a' | 'b' | 'c'
interface Series { key: string; label: string; cls: Cls; shape?: 'sq' | 'ci' }
interface Row { label: string; values: Record<string, { v: number; e?: number } | undefined> }

/** Horizontal bars (or dots) per row, one bar per series, optional error bar and reference line. */
function HBars({ rows, series, max, fmt, refLine, dots, unit }: {
  rows: Row[]; series: Series[]; max?: number; fmt: (v: number) => string
  refLine?: { v: number; label: string }; dots?: boolean; unit: string
}) {
  const W = 380, L = 132, R = 44, T = refLine ? 16 : 6
  const band = dots ? 18 : 8 + series.length * 11
  const H = T + rows.length * band + 36
  const all = rows.flatMap((r) => series.map((s) => (r.values[s.key]?.v ?? 0) + (r.values[s.key]?.e ?? 0)))
  const hi = max ?? niceMax(Math.max(...all, refLine?.v ?? 0))
  const X = (v: number) => L + (Math.max(0, Math.min(v, hi)) / hi) * (W - L - R)
  const mant = hi / 10 ** Math.floor(Math.log10(hi))
  const nt = Math.abs(mant - 5) < 1e-9 || Math.abs(mant - 2.5) < 1e-9 ? 5 : 4 // round tick steps (0.1, 0.5, 25...)
  const ticks = Array.from({ length: nt + 1 }, (_, i) => (i * hi) / nt)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${rows.length} rows, ${series.map((s) => s.label).join(' vs ')}, in ${unit}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="ch-grid" x1={X(t)} x2={X(t)} y1={T} y2={H - 32} />
          <text className="ch-tick" x={X(t)} y={H - 20} textAnchor="middle">{fmt(t)}</text>
        </g>
      ))}
      <line className="ch-axis" x1={L} x2={L} y1={T} y2={H - 32} />
      <text className="ch-label" x={(L + W - R) / 2} y={H - 4} textAnchor="middle">{unit}</text>
      {rows.map((r, i) => {
        const y0 = T + i * band
        return (
          <g key={r.label}>
            <text className="ch-label" x={L - 6} y={y0 + band / 2 + 3.5} textAnchor="end">{r.label}</text>
            {series.map((s, j) => {
              const d = r.values[s.key]
              if (!d) return null
              const y = dots ? y0 + band / 2 : y0 + 4 + j * 11 + 4.5
              return (
                <g key={s.key}>
                  {dots ? (
                    s.shape === 'sq'
                      ? <rect className={`ch-${s.cls}`} x={X(d.v) - 3.5} y={y - 3.5} width={7} height={7} />
                      : <circle className={`ch-${s.cls}`} cx={X(d.v)} cy={y} r={3.8} />
                  ) : (
                    <rect className={`ch-bar-${s.cls}`} x={L} y={y - 4.5} width={Math.max(1, X(d.v) - L)} height={9} />
                  )}
                  {d.e != null && d.e > 0 && (
                    <line className={`ch-${s.cls} ch-err`} x1={X(d.v - d.e)} x2={X(d.v + d.e)} y1={y} y2={y} />
                  )}
                  {(!dots || series.length === 1) && (
                    <text className="ch-val" x={X(d.v + (d.e ?? 0)) + 4} y={y + 3.5}>{fmt(d.v)}</text>
                  )}
                </g>
              )
            })}
          </g>
        )
      })}
      {refLine && (
        <g>
          <line className="ch-target" x1={X(refLine.v)} x2={X(refLine.v)} y1={T - 12} y2={H - 32} />
          <text className="ch-val" x={X(refLine.v) + 3} y={T - 5}>{refLine.label}</text>
        </g>
      )}
    </svg>
  )
}

const niceMax = (v: number) => {
  if (v <= 0) return 1
  const p = 10 ** Math.floor(Math.log10(v))
  const m = v / p
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p
}

function Key({ series }: { series: Series[] }) {
  return (
    <div className="ch-key">
      {series.map((s) => <span key={s.key}><i className={`k-${s.cls} ${s.shape ?? 'sq'}`} />{s.label}</span>)}
    </div>
  )
}

function Fig({ title, caption, source, children, series }: { title: string; caption: string; source: string; children: ReactNode; series?: Series[] }) {
  return (
    <figure className="res-fig">
      <h3>{title}</h3>
      {series && <Key series={series} />}
      {children}
      <figcaption>
        <span>{caption}</span>
        <span className="src">source: runs/summaries/{source}</span>
      </figcaption>
    </figure>
  )
}

function Section({ id, title, lede, children, missing }: { id: string; title: string; lede: string; children: ReactNode; missing?: string | false }) {
  return (
    <section className="res-section" aria-labelledby={`res-${id}`}>
      <h2 id={`res-${id}`}>{title}</h2>
      <p className="lede">{lede}</p>
      {missing ? <p className="empty">{missing}</p> : children}
    </section>
  )
}

/** Optimism gap (predicted − true score of the chosen winners) vs simulator budget, mean ± 95% CI. */
function GapPanel({ rows }: { rows: NonNullable<Results['full_run']>['rows'] }) {
  const W = 300, H = 170, L = 40, R = 10, T = 10, B = 30
  const budgets = rows.map((r) => r.sims)
  const hi = niceMax(Math.max(...rows.flatMap((r) => [r.a_gap[0] + r.a_gap[1], r.b_gap[0] + r.b_gap[1]])))
  const X = (i: number) => L + ((i + 0.5) / budgets.length) * (W - L - R)
  const Y = (v: number) => T + (1 - Math.max(0, v) / hi) * (H - T - B)
  const ser = [
    { k: 'a_gap' as const, cls: 'a', dx: -5 },
    { k: 'b_gap' as const, cls: 'b', dx: 5 },
  ]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Optimism gap for naive and closed-loop search at ${budgets.join(', ')} simulations`}>
      {[0, hi / 2, hi].map((t) => (
        <g key={t}>
          <line className="ch-grid" x1={L} x2={W - R} y1={Y(t)} y2={Y(t)} />
          <text className="ch-tick" x={L - 5} y={Y(t) + 3} textAnchor="end">{f2(t)}</text>
        </g>
      ))}
      <line className="ch-axis" x1={L} x2={W - R} y1={H - B} y2={H - B} />
      {budgets.map((b, i) => <text key={b} className="ch-tick" x={X(i)} y={H - B + 13} textAnchor="middle">{b}</text>)}
      <text className="ch-label" x={(L + W - R) / 2} y={H - 3} textAnchor="middle">simulator runs per search</text>
      {ser.map((s) => (
        <g key={s.k}>
          <path className={`ch-${s.cls} ch-line`} d={rows.map((r, i) => `${i ? 'L' : 'M'}${X(i) + s.dx},${Y(r[s.k][0])}`).join('')} />
          {rows.map((r, i) => {
            const [m, e] = r[s.k]
            const x = X(i) + s.dx
            return (
              <g key={i}>
                <line className={`ch-${s.cls} ch-err`} x1={x} x2={x} y1={Y(m - e)} y2={Y(m + e)} />
                {s.cls === 'a' ? <circle className="ch-a" cx={x} cy={Y(m)} r={3.4} /> : <rect className="ch-b" x={x - 3.2} y={Y(m) - 3.2} width={6.4} height={6.4} />}
              </g>
            )
          })}
        </g>
      ))}
    </svg>
  )
}

export function ResultsView({ results: R }: { results: Results | null }) {
  if (!R) {
    return (
      <section className="work" aria-labelledby="res-h">
        <h1 id="res-h">Results</h1>
        <p className="empty">No results exported. Run the experiments, then <code>python scripts/web/export_web.py</code>.</p>
      </section>
    )
  }
  const err = (x: unknown) => (x && typeof x === 'object' && 'error' in x ? String((x as { error: string }).error) : false)
  const AB: Series[] = [
    { key: 'a', label: 'Run A: naive surrogate search', cls: 'a', shape: 'ci' },
    { key: 'b', label: 'Run B: closed-loop validation', cls: 'b', shape: 'sq' },
  ]

  // full run, grouped by mission
  const fr = R.full_run && !err(R.full_run) ? R.full_run : null
  const byMission = new Map<string, NonNullable<Results['full_run']>['rows']>()
  for (const r of fr?.rows ?? []) byMission.set(r.mission, [...(byMission.get(r.mission) ?? []), r].sort((a, b) => a.sims - b.sims))
  const nRuns = fr?.rows.reduce((a, r) => a + r.n, 0) ?? 0
  const calWins = fr?.rows.reduce((a, r) => a + r.b_better_calibrated, 0) ?? 0
  const meanGap = (k: 'a_gap' | 'b_gap') => (fr ? fr.rows.reduce((a, r) => a + r[k][0], 0) / fr.rows.length : 0)

  const gm = R.gnn_vs_mlp && !err(R.gnn_vs_mlp) ? R.gnn_vs_mlp : null
  const cv = R.corpus_value && !err(R.corpus_value) ? R.corpus_value : null
  const cal = R.calibration && !err(R.calibration) ? R.calibration : null
  const gen = R.generative && !err(R.generative) ? R.generative : null
  const mf = R.multifidelity && !err(R.multifidelity) ? R.multifidelity : null
  const bn = R.bench

  const ML: Series[] = [
    { key: 'mlp', label: 'MLP ensemble', cls: 'a', shape: 'ci' },
    { key: 'gnn', label: 'Graph neural net', cls: 'b', shape: 'sq' },
  ]
  const genMethods = ['random', 'random+surrogate', 'ga', 'cvae', 'cvae+surrogate']
  const mfS = mf?.summary as Record<string, Record<string, number>> | undefined

  return (
    <section className="work" aria-labelledby="res-h">
      <header className="work-head">
        <div>
          <h1 id="res-h">Results</h1>
          <p className="lede">
            Headline numbers from the recorded experiments. Every chart names the summary file it reads; scores are simulator outputs on a
            0–1 scale, not flight data.
          </p>
        </div>
      </header>

      <Section id="ab" title="Naive vs closed-loop search" lede="Run A trusts the surrogate's top picks; Run B re-checks candidates in the simulator and retrains each round. The optimism gap is how much the surrogate over-promised on the designs each run chose." missing={!fr && (err(R.full_run) || 'full_run_report.json not produced yet.')}>
        {fr && (
          <>
            <dl className="res-kpis">
              <div><dt>Searches</dt><dd>{nRuns}<small>{byMission.size} missions × 4 budgets</small></dd></div>
              <div><dt>Mean gap, Run A</dt><dd>{f3(meanGap('a_gap'))}</dd></div>
              <div><dt>Mean gap, Run B</dt><dd>{f3(meanGap('b_gap'))}</dd></div>
              <div><dt>B better calibrated</dt><dd>{calWins}/{nRuns}<small>{pct(calWins / Math.max(nRuns, 1))}</small></dd></div>
            </dl>
            <div className="res-grid">
              {[...byMission.entries()].map(([m, rows]) => (
                <Fig key={m} title={mname(m)} series={AB} source={fr.source}
                  caption={`At ${rows[0].sims} sims the gap is ${f3(rows[0].a_gap[0])} for A and ${f3(rows[0].b_gap[0])} for B; y is predicted minus true score, bars are 95% CIs over ${rows[0].n} seeds.`}>
                  <GapPanel rows={rows} />
                </Fig>
              ))}
            </div>
          </>
        )}
      </Section>

      <Section id="gnn" title="Surrogate: graph net vs MLP" lede="Mean absolute error of the predicted score on designs that use parts the model never saw in training, and on a random split." missing={!gm && (err(R.gnn_vs_mlp) || 'gnn_vs_mlp.json not produced yet.')}>
        {gm && (
          <div className="res-grid">
            {Object.entries(gm.missions).map(([m, sp]) => (
              <Fig key={m} title={mname(m)} series={ML} source={gm.source}
                caption={`On unseen parts the graph net's error is ${f3(sp.unseen_parts.gnn.mae)} vs ${f3(sp.unseen_parts.mlp.mae)} for the MLP; dashed line is the predict-the-mean baseline.`}>
                <HBars unit="MAE (score)" fmt={f2} series={ML}
                  refLine={{ v: sp.unseen_parts.mlp.baseline_mae, label: 'baseline' }}
                  rows={(['unseen_parts', 'random_split'] as const).filter((k) => sp[k]).map((k) => ({
                    label: k === 'unseen_parts' ? 'Unseen parts' : 'Random split',
                    values: { mlp: { v: sp[k].mlp.mae }, gnn: { v: sp[k].gnn.mae } },
                  }))} />
              </Fig>
            ))}
          </div>
        )}
      </Section>

      <Section id="corpus" title="Value of the training corpus" lede={`Same model, different training data: ${cv ? cv.test.uniform.toLocaleString() : ''} uniform test designs and ${cv ? cv.test.boundary.toLocaleString() : ''} hard ones near the pass/fail boundary.`} missing={!cv && (err(R.corpus_value) || 'corpus_value.json not produced yet.')}>
        {cv && (
          <div className="res-grid">
            {Object.entries(cv.arms).map(([model, arms]) => {
              const S: Series[] = [{ key: 'uniform', label: 'Uniform test', cls: 'b' }, { key: 'boundary', label: 'Boundary test', cls: 'c' }]
              const lab = (k: string, n: number) => `${k.startsWith('a_') ? 'Uniform' : k.startsWith('b_') ? 'Active' : 'Full corpus'}, ${n.toLocaleString()}`
              return (
                <Fig key={model} title={`${model === 'mlp' ? 'MLP' : 'Graph net'}: success AUC`} series={S} source={cv.source}
                  caption="Area under the ROC curve for predicting pass/fail; 0.5 is a coin flip. Rows give sampling strategy and training rows.">
                  <HBars unit="AUC" fmt={f2} max={1} series={S} refLine={{ v: 0.5, label: 'chance' }}
                    rows={Object.entries(arms).map(([k, a]) => ({ label: lab(k, a.n_train), values: { uniform: { v: a.uniform.success_auc }, boundary: { v: a.boundary.success_auc } } }))} />
                </Fig>
              )
            })}
          </div>
        )}
      </Section>

      <Section id="cal" title="Calibrated uncertainty" lede="Share of test designs whose true score falls inside the predicted interval. The target is 90%; raw ensemble spread is over-confident, conformal calibration fixes it." missing={!cal && (err(R.calibration) || 'calibration.json not produced yet.')}>
        {cal && (() => {
          const held = Object.keys(cal.held_out)
          const S: Series[] = [
            { key: 'pooled', label: 'In-distribution missions', cls: 'b', shape: 'sq' },
            ...held.map((h, i) => ({ key: h, label: `Held out: ${mname(h)}`, cls: (i ? 'c' : 'a') as Cls, shape: 'ci' as const })),
          ]
          const rows = Object.keys(cal.pooled).map((m) => ({
            label: CAL[m] ?? m,
            values: Object.fromEntries([['pooled', { v: cal.pooled[m][0] }], ...held.map((h) => [h, cal.held_out[h][m] ? { v: cal.held_out[h][m][0] } : undefined])]),
          }))
          return (
            <div className="res-grid">
              <Fig title="Interval coverage" series={S} source={cal.source}
                caption={`Split conformal hits ${pct(cal.pooled['split_0.1']?.[0] ?? 0)} pooled vs ${pct(cal.pooled['2sigma']?.[0] ?? 0)} for raw ±2σ; ${cal.n_calib.toLocaleString()} calibration rows.`}>
                <HBars dots unit="coverage" fmt={pct} max={1} series={S} rows={rows} refLine={{ v: cal.target, label: '90% target' }} />
              </Fig>
              <Fig title="Interval width (pooled)" source={cal.source}
                caption="The price of honest coverage: conformal intervals are wider. Normalized conformal keeps coverage with narrower bands.">
                <HBars unit="width (score)" fmt={f2} series={[{ key: 'w', label: 'width', cls: 'b' }]}
                  rows={Object.keys(cal.pooled).map((m) => ({ label: CAL[m] ?? m, values: { w: { v: cal.pooled[m][1] } } }))} />
              </Fig>
            </div>
          )
        })()}
      </Section>

      <Section id="gen" title="Generative design" lede={`Robust success rate (passes on all verification terrains) of ${gen?.budget ?? ''} designs per method, mean ± sd over ${gen?.reps ?? ''} repeats. ${gen ? mname(gen.holdout) : ''} was held out of training.`} missing={!gen && (err(R.generative) || 'generative_eval.json not produced yet.')}>
        {gen && (
          <>
            <div className="res-grid">
              {Object.entries(gen.summary).map(([m, meths]) => (
                <Fig key={m} title={`${mname(m)}${m === gen.holdout ? ' (held out)' : ''}`} source={gen.source}
                  caption={`CVAE + surrogate: ${pct(meths['cvae+surrogate']?.robust_success_rate?.[0] ?? 0)} vs ${pct(meths.random?.robust_success_rate?.[0] ?? 0)} for random valid designs.`}>
                  <HBars unit="robust success" fmt={pct} max={1} series={[{ key: 'r', label: 'robust success', cls: 'b' }]}
                    rows={genMethods.filter((k) => meths[k]?.robust_success_rate).map((k) => ({
                      label: METHOD[k] ?? k,
                      values: { r: { v: meths[k].robust_success_rate![0], e: meths[k].robust_success_rate![1] } },
                    }))} />
                </Fig>
              ))}
            </div>
            {Object.keys(gen.upgrades.summary).length > 0 && (
              <>
                <h3 className="res-sub">Upgrades: conformal lower bound, latent search, few-shot adaptation</h3>
                <div className="res-grid">
                  {Object.entries(gen.upgrades.summary).map(([m, meths]) => (
                    <Fig key={m} title={`${mname(m)}${gen.upgrades.holdout.includes(m) ? ' (held out)' : ''}`} source={gen.source}
                      caption={`Best: ${(() => { const b = Object.entries(meths).filter(([, v]) => v.robust_success_rate).sort((a, b) => b[1].robust_success_rate![0] - a[1].robust_success_rate![0])[0]; return b ? `${METHOD[b[0]] ?? b[0]} at ${pct(b[1].robust_success_rate![0])}` : 'n/a' })()} robust success, ${gen.upgrades.reps} repeats.`}>
                      <HBars unit="robust success" fmt={pct} max={1} series={[{ key: 'r', label: 'robust success', cls: 'c' }]}
                        rows={Object.entries(meths).filter(([, v]) => v.robust_success_rate).map(([k, v]) => ({
                          label: METHOD[k] ?? k, values: { r: { v: v.robust_success_rate![0], e: v.robust_success_rate![1] } },
                        }))} />
                    </Fig>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </Section>

      <Section id="mf" title="Multi-fidelity: MuJoCo rigid-body check" lede="Both arms screen with the fast simulator. The multi-fidelity arm also drives its shortlist through the hardest route section in MuJoCo and learns a correction; winners are then re-driven on held-out terrain." missing={!mf && (err(R.multifidelity) || 'multifidelity.json not produced yet.')}>
        {mf && mfS && (
          <>
            <dl className="res-kpis">
              <div><dt>Baseline winners failing in MuJoCo</dt><dd>{String(mf.summary.baseline_winners_failing_mujoco)}/{String(mf.summary.baseline_winners_total)}</dd></div>
              <div><dt>Held-out pass, baseline</dt><dd>{pct(mfS.heldout_mujoco_pass_rate.baseline)}</dd></div>
              <div><dt>Held-out pass, multi-fidelity</dt><dd>{pct(mfS.heldout_mujoco_pass_rate.multifidelity)}</dd></div>
              <div><dt>MuJoCo cost per search</dt><dd>{(mf.summary.mean_verify_s as number).toFixed(0)} s<small>{(mf.summary.mean_verify_drives as number).toFixed(1)} drives</small></dd></div>
            </dl>
            <div className="res-grid">
              <Fig title="Held-out MuJoCo pass rate per search" series={[{ key: 'base', label: 'Fast-sim only', cls: 'a', shape: 'ci' }, { key: 'mf', label: 'Multi-fidelity', cls: 'b', shape: 'sq' }]} source={mf.source}
                caption={`${mf.runs.length} searches (${mf.missions.map(mname).join(', ')} × ${mf.seeds.length} seeds); share of the ${String(mf.summary.picks_per_arm)} winners that pass the rigid-body drive on unseen terrain.`}>
                <HBars dots unit="pass rate" fmt={pct} max={1}
                  series={[{ key: 'base', label: 'Fast-sim only', cls: 'a', shape: 'ci' }, { key: 'mf', label: 'Multi-fidelity', cls: 'b', shape: 'sq' }]}
                  rows={mf.runs.map((r) => ({ label: `${mname(r.mission)} s${r.seed}`, values: { base: { v: r.baseline_pass }, mf: { v: r.mf_pass } } }))} />
              </Fig>
              {mf.gif && (
                <figure className="res-fig">
                  <h3>A CAD-built rover driving its route section in MuJoCo</h3>
                  <img className="res-gif" src={`./data/${mf.gif}`} alt="Animated MuJoCo simulation of an articulated rover built from its CAD model driving over a terrain section" loading="lazy" />
                  <figcaption><span>Rigid-body contact on an articulated chassis built from the CAD model; the fast simulator uses lumped physics instead.</span><span className="src">source: docs/img/mujoco_drive.gif</span></figcaption>
                </figure>
              )}
            </div>
          </>
        )}
      </Section>

      <Section id="bench" title="JAX and GPU benchmarks" lede="Wall-clock on this laptop (CPU and AMD integrated GPU via DirectML). Lower is better." missing={!bn && 'bench_accel.json / bench_gpu.json not produced yet.'}>
        {bn && (
          <div className="res-grid">
            {bn.physics && (
              <Fig title={`Physics: ${bn.physics.n_designs.toLocaleString()} designs × ${bn.physics.n_segments.toLocaleString()} segments`} source="bench_accel.json"
                series={[{ key: 'np', label: 'NumPy', cls: 'a' }, { key: 'jax', label: `JAX (${bn.physics.backend}, jit)`, cls: 'b' }]}
                caption={Object.entries(bn.physics.missions).map(([m, v]) => `${mname(m)} (${v.drive_model}): ${v.speedup.toFixed(0)}× faster`).join('; ') + '; results agree to 1e-14.'}>
                <HBars unit="seconds" fmt={(v) => (v >= 10 ? v.toFixed(0) : v.toFixed(1))}
                  series={[{ key: 'np', label: 'NumPy', cls: 'a' }, { key: 'jax', label: 'JAX', cls: 'b' }]}
                  rows={Object.entries(bn.physics.missions).map(([m, v]) => ({ label: mname(m), values: { np: { v: v.numpy_s }, jax: { v: v.jax_s } } }))} />
              </Fig>
            )}
            {bn.gpu && (
              <Fig title={`Surrogate training, ${bn.gpu.rows.toLocaleString()} rows`} source="bench_gpu.json"
                series={[{ key: 'cpu', label: 'CPU', cls: 'a' }, { key: 'gpu', label: 'Integrated GPU (DirectML)', cls: 'b' }]}
                caption="The iGPU only pays off for the larger networks; the default small model trains faster on the CPU.">
                <HBars unit="fit seconds" fmt={(v) => v.toFixed(0)}
                  series={[{ key: 'cpu', label: 'CPU', cls: 'a' }, { key: 'gpu', label: 'GPU', cls: 'b' }]}
                  rows={[...new Set(bn.gpu.results.map((r) => r.model))].map((m) => ({
                    label: m,
                    values: {
                      cpu: (() => { const r = bn.gpu!.results.find((x) => x.model === m && x.device === 'cpu'); return r ? { v: r.fit_s } : undefined })(),
                      gpu: (() => { const r = bn.gpu!.results.find((x) => x.model === m && x.device !== 'cpu'); return r ? { v: r.fit_s } : undefined })(),
                    },
                  }))} />
              </Fig>
            )}
          </div>
        )}
      </Section>
    </section>
  )
}
