import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import type { Page } from '@playwright/test'
import { test, expect, go, noHOverflow } from '../fixtures'
import { SNAP } from '../snapshot'

/* The full playthrough: Mission lands on the best run, the player replays a design start to end,
 * stops at a failure with an explanation, compares with the previous design and switches seeds.
 * PLAYTHROUGH_DIR: where the review screenshots go (default: the test output folder). */

const runs = SNAP.runs as (typeof SNAP.runs[number] & { best_score: number | null; status?: string })[]
const best = [...runs].sort((a, b) => Number(b.stop_reason === 'converged') - Number(a.stop_reason === 'converged') || (b.best_score ?? 0) - (a.best_score ?? 0) || a.n_iterations - b.n_iterations)[0]
// a failing proposal in a run (not the start), on its run's own seed, so the 3D drive and callout both show
const failing = SNAP.iterations.find((r) => r.idx > 0 && r.sim_mode !== 'SUCCESS' && r.sim_mode !== 'COMMS_LOSS')!
const failRun = runs.find((r) => r.id === failing.run_id)!
const shot = async (page: Page, name: string, info: { outputPath: (n: string) => string }) => {
  const dir = process.env.PLAYTHROUGH_DIR
  if (dir) mkdirSync(dir, { recursive: true })
  await page.mouse.move(0, 0)
  await page.screenshot({ path: dir ? join(dir, `${name}.png`) : info.outputPath(`${name}.png`) })
}
const speed = (page: Page, v: number) => page.locator('.pt-controls select').selectOption(String(v))
const card = (page: Page, idx: number, role: string) => page.locator('.rp-iters > li.rp-row').nth(idx).locator(`.rp-card.r-${role}`)

test.describe('Playthrough', () => {
  test('Mission opens the best run, playing the best design over the whole route', async ({ page, problems }) => {
    void problems
    await page.addInitScript(() => { try { localStorage.removeItem('bogie-mission') } catch { /* */ } })
    await go(page, '#/mission')
    await expect(page).toHaveURL(new RegExp(`#/mission/${best.mission}$`))
    await expect(page.locator('.rp-caption .rp-tag.kept', { hasText: 'best design' })).toBeVisible()
    await expect(page.locator('.mrun-saved tr.on')).toHaveCount(1)
    await expect(page.locator('.ms-svg').first()).toBeVisible()
    await expect(page.locator('.rp-schem-svg svg')).toBeVisible()
    const scrub = page.getByRole('slider', { name: 'Scrub the traverse' })
    const v0 = Number(await scrub.inputValue())
    await expect.poll(async () => Number(await scrub.inputValue()), { message: 'the clock runs' }).toBeGreaterThan(v0)
    await expect(page.locator('.pt-out.live')).toBeVisible()
    // the picker is one click away
    await page.locator('.mhead-meta a', { hasText: 'All missions' }).click()
    await expect(page).toHaveURL(/#\/missions$/)
    await expect(page.getByRole('heading', { name: 'Choose a mission' })).toBeVisible()
  })

  test('a failing design stops at its failure with what, where, why and the next fix', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/${failRun.mission}/run/${failRun.id}`)
    await card(page, failing.idx, failing.role).click()
    await expect(card(page, failing.idx, failing.role)).toHaveAttribute('aria-pressed', 'true')
    const fail = page.locator('.ms-ev.k-fail').first()
    await expect(fail).toBeVisible()
    await fail.click()
    const co = page.locator('.pt-callout')
    await expect(co).toBeVisible()
    await expect(co.locator('h3')).not.toBeEmpty()
    await expect(co.locator('.pt-c-when')).toContainText(/At [\d,]+ m of [\d,]+ m/)
    await expect(co.locator('.pt-c-why > div').first()).toBeVisible()
    await expect(co.locator('.pt-c-next')).toBeVisible()
    await expect(page.locator('.ms-stopbar')).toHaveCount(1)
  })

  test('compare overlays the previous design; seeds switch', async ({ page, problems }) => {
    void problems
    await go(page, `#/mission/${best.mission}/run/${best.id}`)
    await expect(page.locator('.pt-compare')).toBeVisible()
    await page.locator('.pt-compare input').check()
    await expect(page.locator('.ms-soc-ghost')).toHaveCount(1)
    await expect(page.locator('.pt-legend .lg-ghost')).toHaveCount(1)
    const seeds = page.getByRole('radiogroup', { name: 'Terrain seed' }).getByRole('radio')
    expect(await seeds.count()).toBe(3)
    await seeds.nth(1).click()
    await expect(seeds.nth(1)).toHaveAttribute('aria-checked', 'true')
    await expect(page.locator('.pt-follow')).toBeVisible()
  })

  for (const [size, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, mobile: { width: 390, height: 844 } })) {
    for (const colorScheme of ['light', 'dark'] as const) {
      test(`screenshots ${size} ${colorScheme}`, async ({ page, problems }, info) => {
        test.setTimeout(120_000)
        void problems
        await page.setViewportSize(viewport)
        await page.emulateMedia({ colorScheme })
        await go(page, `#/mission/${best.mission}`)
        await expect(page.locator('.ms-svg').first()).toBeVisible()
        await expect(page.locator('.rp-stage canvas')).toBeVisible({ timeout: 30_000 })
        await speed(page, 16)
        await page.waitForTimeout(2500)
        await noHOverflow(page)
        await page.locator('.rp-stage').scrollIntoViewIfNeeded()
        await shot(page, `${size}-${colorScheme}-1-landing-midplay`, info)

        await go(page, `#/mission/${failRun.mission}/run/${failRun.id}`)
        await card(page, failing.idx, failing.role).click()
        await page.locator('.ms-ev.k-fail').first().click()
        await expect(page.locator('.pt-callout')).toBeVisible()
        await page.waitForTimeout(400)
        await page.locator('.pt-callout').scrollIntoViewIfNeeded()
        await noHOverflow(page)
        await shot(page, `${size}-${colorScheme}-2-failure-callout`, info)

        await go(page, `#/mission/${best.mission}/run/${best.id}`)
        await page.locator('.pt-compare input').check()
        await speed(page, 32)
        await page.waitForTimeout(2000)
        await page.locator('.ms-svg').last().scrollIntoViewIfNeeded()
        await shot(page, `${size}-${colorScheme}-3-compare`, info)

        const seeds = page.getByRole('radiogroup', { name: 'Terrain seed' }).getByRole('radio')
        await seeds.nth(2).click()
        await page.waitForTimeout(1500)
        await page.locator('.pt-seeds').scrollIntoViewIfNeeded()
        await shot(page, `${size}-${colorScheme}-4-seed`, info)
      })
    }
  }
})
