import { test, expect, go, subviewLoaded } from '../fixtures'
import { SNAP } from '../snapshot'

const MID = 'titan_dunes_v1'
const SNAP_RUN = SNAP.runs.find((r) => r.mission === MID)!.id

test.describe('Mission picker (server down)', () => {
  test('all missions render with suspect chips; select one', async ({ page, problems }) => {
    void problems
    await go(page, '#/missions')
    const cards = page.locator('.mcards > li')
    await expect(cards).toHaveCount(SNAP.missions.length)
    for (let i = 0; i < SNAP.missions.length; i++) {
      expect(await cards.nth(i).locator('.chips > li').count(), `mission card ${i} chips`).toBeGreaterThan(0)
    }
    await page.locator(`a.mcard[href="#/mission/${MID}"]`).click()
    await expect(page).toHaveURL(new RegExp(`#/mission/${MID}$`))
    await expect(page.locator('.mhead h1')).toBeVisible()
    await expect(page.locator('.mhead .chips > li').first()).toBeVisible()
    await expect(page.getByRole('button', { name: 'Run simulation' })).toBeVisible()
  })

  test('offline hint shows (one line) and saved snapshot runs are listed', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/${MID}`)
    const hint = page.locator('.mhead-a .fine', { hasText: 'rover-sim serve' })
    await expect(hint).toBeVisible()
    const lh = await hint.evaluate((el) => {
      const cs = getComputedStyle(el)
      return { h: el.getBoundingClientRect().height, lh: parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.4 }
    })
    expect.soft(Math.round(lh.h / lh.lh), `offline hint should be one line (height ${lh.h}px, line ${lh.lh}px)`).toBeLessThanOrEqual(1)
    await expect(page.locator('.mrun-saved table tbody tr')).toHaveCount(SNAP.runs.filter((r) => r.mission === MID).length)
    // clicking Run simulation with no server: stays put and keeps the hint
    const btn = page.getByRole('button', { name: 'Run simulation' })
    if (await btn.isDisabled()) {
      await expect(page.getByRole('button', { name: /Retry/ })).toBeVisible()
      await page.getByRole('button', { name: /Retry/ }).click()
      await expect(btn).toBeDisabled()
    } else {
      await btn.click()
    }
    await expect(page).toHaveURL(new RegExp(`#/mission/${MID}$`))
    await expect(hint).toBeVisible()
  })

  test('snapshot run replays with drive animation and card toggle', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/${MID}/run/${SNAP_RUN}`)
    const rows = page.locator('.rp-iters > li.rp-row')
    await expect(rows.first()).toBeVisible()
    await expect(rows).toHaveCount(SNAP.runs.find((r) => r.id === SNAP_RUN)!.n_iterations + 1)
    await expect(rows.first().locator('.st-badge')).toHaveText('Random start')
    await expect(page.locator('.rp-summary')).toContainText(/Converged|iteration limit|No untried/)
    await expect(page.locator('.rp-stage canvas')).toBeVisible({ timeout: 30_000 })
    const sur = page.locator('.rp-row').nth(1).locator('.rp-card.r-surrogate')
    if (await sur.count()) {
      await sur.click()
      await expect(sur).toHaveAttribute('aria-pressed', 'true')
      await expect(page.locator('.rp-caption .st-badge')).toHaveText('Surrogate')
    }
    const cri = page.locator('.rp-row').nth(1).locator('.rp-card.r-critic')
    await cri.click()
    await expect(cri).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.rp-caption .st-badge')).toHaveText('Critic')
    // a multi-change proposal lists every change, with an "N changes" badge
    const multi = page.locator('.rp-card').filter({ has: page.locator('.rp-tag.multi') }).first()
    if (await multi.count()) {
      const n = parseInt(await multi.locator('.rp-tag.multi').innerText(), 10)
      expect(n).toBeGreaterThan(1)
      await expect(multi.locator('.rp-change-1')).toHaveCount(n)
    }
  })

  for (const tab of ['gallery', 'repairs'] as const) {
    test(`subsection ${tab} loads, survives reload (deep link)`, async ({ page, problems }) => {
      void problems
      await go(page, `#/mission/${MID}`)
      await page.getByRole('navigation', { name: 'Mission sections' }).getByRole('link', { name: tab === 'gallery' ? 'Design gallery' : 'Repair cases' }).click()
      await expect(page).toHaveURL(new RegExp(`#/mission/${MID}/${tab}$`))
      await subviewLoaded(page)
      await page.reload()
      await subviewLoaded(page)
      await expect(page.locator('.mhead h1')).toBeVisible()
    })
  }

  test('gallery shows the selected mission (not a fixed one)', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/europa_ice_v1/gallery`)
    await subviewLoaded(page)
    const t1 = await page.locator('.subview').innerText()
    await go(page, `#/mission/mars_rocky_v1/gallery`)
    await page.reload()
    await subviewLoaded(page)
    const t2 = await page.locator('.subview').innerText()
    expect(t1).not.toEqual(t2)
  })

  test('deep link to run survives reload', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/${MID}/run/${SNAP_RUN}`)
    await page.reload()
    await expect(page.locator('.rp-iters > li.rp-row').first()).toBeVisible()
  })

  for (const [legacy, target] of [['#gallery', /#\/mission\/mars_rocky_v1\/gallery$/], ['#runs', /#\/logs\/experiments$/], ['#studio', /#\/missions$/], ['#results', /#\/home\/results$/], ['#catalog', /#\/home\/catalog$/], ['#repairs', /#\/mission\/mars_rocky_v1\/repairs$/], ['#past', /#\/missions$/]] as const) {
    test(`legacy ${legacy} redirects`, async ({ page, problems }) => {
      void problems
      await go(page, legacy)
      await expect(page).toHaveURL(target)
      await expect(page.locator('main')).not.toBeEmpty()
    })
  }

  test('unknown mission id falls back to the picker without errors', async ({ page, problems }) => {
    void problems
    await go(page, '#/mission/does_not_exist')
    await expect(page.getByRole('heading', { name: 'Choose a mission' })).toBeVisible()
  })
})
