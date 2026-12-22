import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

/* Independent re-implementation of the Logs filters over the exported snapshot, used to
 * cross-check what the page shows (not a copy of runs.ts::matches). */
const here = dirname(fileURLToPath(import.meta.url))
export const SNAP = JSON.parse(readFileSync(join(here, '..', 'public', 'data', 'runs_snapshot', 'index.json'), 'utf8')) as {
  missions: { id: string; name: string; suspects: { cls: string; label: string }[] }[]
  runs: { id: string; mission: string; n_iterations: number; stop_reason: string }[]
  iterations: { run_id: string; idx: number; role: string; won: boolean; kept: boolean; mission: string; sim_mode: string; fail_terrain: string[]; design: { parts: Record<string, string> }; n_changes?: number }[]
}
export type F = { mission?: string; suspect?: string; part?: string; used?: 'true' | 'false'; mode?: string; proposer_won?: string; changes?: 'single' | 'multi' }

export function expected(f: F) {
  const roundKey = (r: { run_id: string; idx: number }) => `${r.run_id}#${r.idx}`
  const decided = new Set(SNAP.iterations.filter((r) => r.idx > 0 && r.won).map(roundKey))
  const rows = SNAP.iterations.filter((r) => {
    if (f.mission && r.mission !== f.mission) return false
    if (f.suspect && !r.fail_terrain.includes(f.suspect)) return false
    if (f.mode && r.sim_mode !== f.mode) return false
    if (f.proposer_won === 'tie' && (r.idx === 0 || decided.has(roundKey(r)))) return false
    if (f.proposer_won && f.proposer_won !== 'tie' && !(r.role === f.proposer_won && r.won)) return false
    if (f.changes === 'single' && (r.n_changes ?? 1) !== 1) return false
    if (f.changes === 'multi' && (r.n_changes ?? 1) < 2) return false
    if (f.part) {
      const has = Object.values(r.design.parts).includes(f.part)
      if (f.used === 'false' ? has : !has) return false
    }
    return true
  })
  const byIter = !!(f.suspect || f.part || f.mode || f.proposer_won || f.changes)
  const runIds = new Set(rows.map((r) => r.run_id))
  const runs = SNAP.runs.filter((r) => (!f.mission || r.mission === f.mission) && (!byIter || runIds.has(r.id)))
  const later = rows.filter((r) => r.idx > 0)
  const rounds = new Set(later.map(roundKey)).size
  const surrogate = later.filter((r) => r.won && r.role === 'surrogate').length
  const critic = later.filter((r) => r.won && r.role === 'critic').length
  return { runs: runs.length, sims: rows.length, rounds, surrogate, critic, kept: later.filter((r) => r.kept).length }
}

/** A frequent part and the suspect class seen most often in failures, for meaningful filters. */
export function samples() {
  const parts = new Map<string, number>()
  const sus = new Map<string, number>()
  for (const r of SNAP.iterations) {
    for (const p of Object.values(r.design.parts)) parts.set(p, (parts.get(p) ?? 0) + 1)
    for (const s of r.fail_terrain) sus.set(s, (sus.get(s) ?? 0) + 1)
  }
  const n = SNAP.iterations.length
  const part = [...parts].filter(([, c]) => c < n).sort((a, b) => b[1] - a[1])[0][0] // used by some, not all
  const suspect = [...sus].sort((a, b) => b[1] - a[1])[0][0]
  const modes = [...new Set(SNAP.iterations.map((r) => r.sim_mode))]
  return { part, suspect, modes }
}
