import { test, expect, go, showCount, stat, subviewLoaded } from '../fixtures'
import type { Page } from '@playwright/test'
import { expected, samples, SNAP, type F } from '../snapshot'

const shown = async (page: Page) => {
  await expect(page.locator('.log-stats')).toBeVisible()
  const n = async (k: string) => parseInt((await stat(page, k).innerText()).trim(), 10)
  const c = async (k: 'Runs' | 'Simulations') => parseInt((await showCount(page, k).innerText()).trim(), 10)
  return { runs: await c('Runs'), sims: await c('Simulations'), rounds: await n('Rounds'), surrogate: await n('Surrogate won'), critic: await n('Critic won'), kept: await n('Kept \\(improved\\)') }
}
const check = async (page: Page, f: F) => {
  const want = expected(f)
  await expect.poll(() => shown(page), { message: `counts for ${JSON.stringify(f)}` }).toEqual(want)
  return want
}
const combo = (page: Page, name: string) => page.getByRole('combobox', { name: name === 'Suspect (failed on)' ? /Suspect|Terrain failed on/ : name })

test.describe('Logs (snapshot)', () => {
  test('unfiltered counts match the snapshot; win bar label', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    await expect(page.locator('.work-head .lede')).toContainText('snapshot')
    const w = await check(page, {})
    await expect(page.locator('table.runs-t tbody tr')).toHaveCount(w.runs)
    await expect(page.locator('.winbar')).toHaveAttribute('aria-label', `Surrogate won ${w.surrogate} of ${w.rounds} rounds, critic ${w.critic}, ties ${w.rounds - w.surrogate - w.critic}`)
  })

  test('mission filter', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    const mid = 'lunar_south_pole_v1'
    await combo(page, 'Mission').selectOption(mid)
    await expect(page).toHaveURL(/mission=lunar_south_pole_v1/)
    const w = await check(page, { mission: mid })
    await expect(page.locator('table.runs-t tbody tr')).toHaveCount(w.runs)
    await page.reload()
    await expect(combo(page, 'Mission')).toHaveValue(mid)
    await check(page, { mission: mid })
  })

  test('suspect filter (options follow the mission)', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs?mission=europa_ice_v1')
    const mSus = SNAP.missions.find((m) => m.id === 'europa_ice_v1')!.suspects.map((s) => s.cls)
    // the options fill in once the (now larger) snapshot has loaded
    const opts = () => combo(page, 'Suspect (failed on)').locator('option').evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value).filter(Boolean))
    await expect.poll(async () => { const o = await opts(); return mSus.filter((s) => !o.includes(s)) }, { message: 'mission suspects in the dropdown' }).toEqual([])
    const pick = mSus.find((s) => expected({ mission: 'europa_ice_v1', suspect: s }).sims > 0) ?? mSus[0]
    await combo(page, 'Suspect (failed on)').selectOption(pick)
    await expect(page).toHaveURL(new RegExp(`suspect=${pick}`))
    await check(page, { mission: 'europa_ice_v1', suspect: pick })
    // changing mission clears the suspect
    await combo(page, 'Mission').selectOption('')
    await expect(page).not.toHaveURL(/suspect=/)
  })

  test('every terrain a design failed on is selectable as a suspect', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    await expect(page.locator('.log-stats')).toBeVisible()
    const opts = await combo(page, 'Suspect (failed on)').locator('option').evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value).filter(Boolean))
    const failed = [...new Set(SNAP.iterations.flatMap((r) => r.fail_terrain))]
    expect.soft(failed.filter((c) => !opts.includes(c)), 'fail_terrain classes missing from the Suspect dropdown').toEqual([])
  })

  test('part used / not used', async ({ page, problems }) => {
    void problems
    const { part } = samples()
    await go(page, '#/logs')
    await expect(page.locator('.log-stats')).toBeVisible()
    await combo(page, 'Part').selectOption(part)
    await expect(page).toHaveURL(new RegExp(`part=${part}`))
    const used = await check(page, { part })
    const g = page.getByRole('group', { name: 'Part used' })
    await expect(g.getByRole('button', { name: 'Used', exact: true })).toHaveAttribute('aria-pressed', 'true')
    await g.getByRole('button', { name: 'Not used' }).click()
    await expect(page).toHaveURL(/used=false/)
    const not = await check(page, { part, used: 'false' })
    expect(used.sims + not.sims).toBe(SNAP.iterations.length)
    await g.getByRole('button', { name: 'Used', exact: true }).click()
    await check(page, { part, used: 'true' })
    await combo(page, 'Part').selectOption('')
    await expect(page).not.toHaveURL(/part=|used=/)
  })

  test('outcome filter', async ({ page, problems }) => {
    void problems
    const { modes } = samples()
    await go(page, '#/logs')
    await expect(page.locator('.log-stats')).toBeVisible()
    for (const m of modes.slice(0, 3)) {
      await combo(page, 'Outcome').selectOption(m)
      await check(page, { mode: m })
    }
  })

  test('round won by (surrogate / critic / tie) and win-rate aggregate', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    const all = await check(page, {})
    for (const who of ['surrogate', 'critic', 'tie'] as const) {
      await combo(page, 'Round won by').selectOption(who)
      await expect(page).toHaveURL(new RegExp(`proposer_won=${who}`))
      const w = await check(page, { proposer_won: who })
      if (who !== 'tie') expect(w.rounds).toBe(all[who])
      else expect(w.rounds).toBe(all.rounds - all.surrogate - all.critic)
    }
  })

  test('changes per proposal (one / two or more); multi-change rows show every change', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    for (const c of ['single', 'multi'] as const) {
      await combo(page, 'Changes per proposal').selectOption(c)
      await expect(page).toHaveURL(new RegExp(`changes=${c}`))
      await check(page, { changes: c })
    }
    if (expected({ changes: 'multi' }).sims > 0) {
      await page.getByRole('group', { name: 'Show' }).getByRole('button', { name: /Simulations/ }).click()
      const cell = page.locator('table.iters-t td.chg').filter({ has: page.locator('.rp-tag.multi') }).first()
      await expect(cell).toContainText(/\d changes/)
      await expect(cell).toContainText('·')
    }
  })

  test('combined filters, iterations table, persist in URL, Clear', async ({ page, problems }) => {
    void problems
    const { part } = samples()
    const f: F = { mission: 'titan_dunes_v1', part, used: 'false' }
    await go(page, `#/logs?mission=${f.mission}&part=${part}&used=false`)
    const w = await check(page, f)
    await page.getByRole('group', { name: 'Show' }).getByRole('button', { name: /Simulations/ }).click()
    // one row per simulation (a page holds 50), plus one group header row per run on the page
    await expect(page.locator('table.iters-t tbody tr:not(.grp)')).toHaveCount(Math.min(w.sims, 50))
    await page.getByRole('link', { name: 'Clear' }).click()
    await expect(page).toHaveURL(/#\/logs$/)
    await check(page, {})
  })

  test('row click opens the replay', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    const row = page.locator('table.runs-t tbody tr').first()
    await row.locator('td').nth(1).click()
    await expect(page).toHaveURL(/#\/mission\/[^/]+\/run\/[^/]+$/)
    await expect(page.locator('.rp-iters > li.rp-row').first()).toBeVisible()
  })

  test('subsection Experiment runs loads', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    await page.getByRole('navigation', { name: 'Log sections' }).getByRole('link', { name: /Experiment runs/ }).click()
    await expect(page).toHaveURL(/#\/logs\/experiments$/)
    await subviewLoaded(page)
    await page.reload()
    await subviewLoaded(page)
  })
})
