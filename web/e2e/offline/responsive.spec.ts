import { test, expect, go, noHOverflow } from '../fixtures'
import { SNAP } from '../snapshot'

const VIEWS: [string, string][] = [
  ['home', '#/'], ['results', '#/home/results'], ['catalog', '#/home/catalog'], ['picker', '#/missions'],
  ['mission', '#/mission/titan_dunes_v1'], ['gallery', '#/mission/titan_dunes_v1/gallery'], ['repairs', '#/mission/titan_dunes_v1/repairs'],
  ['replay', `#/mission/titan_dunes_v1/run/${SNAP.runs.find((r) => r.mission === 'titan_dunes_v1')!.id}`], ['logs', '#/logs'], ['experiments', '#/logs/experiments'],
]
const SIZES = { desktop: { width: 1440, height: 900 }, mobile: { width: 390, height: 844 } }

for (const [size, viewport] of Object.entries(SIZES)) {
  for (const colorScheme of ['light', 'dark'] as const) {
    test.describe(`${size} ${colorScheme}`, () => {
      test.use({ viewport, colorScheme, ...(size === 'mobile' ? { isMobile: true, hasTouch: true } : {}) })
      for (const [name, hash] of VIEWS) {
        test(`${name}: no horizontal overflow, nav usable`, async ({ page, problems }, info) => {
          void problems
          await go(page, hash)
          await expect(page.locator('main .loading')).toHaveCount(0, { timeout: 30_000 })
          await page.waitForTimeout(400)
          await noHOverflow(page)
          const nav = page.getByRole('navigation', { name: 'Primary' })
          for (const l of ['Home', 'Mission', 'Logs']) {
            const a = nav.getByRole('link', { name: l, exact: true })
            await expect(a).toBeVisible()
            await expect(a).toBeInViewport()
            const b = await a.boundingBox()
            if (size === 'mobile') expect.soft(Math.min(b!.width, b!.height), `${l} tap target`).toBeGreaterThanOrEqual(24)
          }
          if (name === 'home') await expect(page.getByRole('link', { name: 'Get started' })).toBeInViewport()
          if (name === 'mission') await expect(page.getByRole('button', { name: 'Run simulation' })).toBeVisible()
          if (name === 'logs') await expect(page.getByRole('combobox', { name: 'Mission' })).toBeVisible()
          const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor)
          const fg = await page.evaluate(() => getComputedStyle(document.querySelector('main h1, main h2, main p') ?? document.body).color)
          const lum = (c: string) => { const [r, g, b] = c.match(/\d+(\.\d+)?/g)!.slice(0, 3).map(Number); return 0.2126 * r + 0.7152 * g + 0.0722 * b }
          if (colorScheme === 'dark') expect.soft(lum(bg), `dark bg ${bg}`).toBeLessThan(80)
          else expect.soft(lum(bg), `light bg ${bg}`).toBeGreaterThan(180)
          expect.soft(Math.abs(lum(bg) - lum(fg)), `text ${fg} vs bg ${bg}`).toBeGreaterThan(90)
          await page.screenshot({ path: info.outputPath(`${size}-${colorScheme}-${name}.png`), fullPage: false })
        })
      }
    })
  }
}
