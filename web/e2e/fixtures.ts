import { test as base, expect, type Page } from '@playwright/test'

export const LIVE_API = 'http://127.0.0.1:8790'
export const DEAD_API = `http://127.0.0.1:${process.env.QA_DEAD_PORT ?? 8797}`

type Problems = { list: string[] }

/** Collects console errors, page errors, failed requests and HTTP >= 400 responses.
 *  Requests to the dead (offline) API are expected and ignored. Each test asserts the list is empty. */
export const test = base.extend<{ api: string; problems: Problems }>({
  api: [LIVE_API, { option: true }],
  problems: async ({ page, api }, use, info) => {
    const list: string[] = []
    const expected = (url: string) => url.startsWith(DEAD_API)
    await page.addInitScript((a) => { try { localStorage.setItem('bogie-api', a) } catch { /* */ } }, api)
    page.on('console', (m) => {
      if (m.type() !== 'error') return
      const loc = m.location()?.url ?? ''
      if (expected(loc) || m.text().includes(DEAD_API)) return
      list.push(`console: ${m.text()} @ ${loc}`)
    })
    page.on('pageerror', (e) => list.push(`pageerror: ${e.message}`))
    page.on('requestfailed', (r) => {
      const why = r.failure()?.errorText ?? ''
      if (expected(r.url()) || why.includes('ERR_ABORTED')) return
      list.push(`requestfailed: ${r.url()} ${why}`)
    })
    page.on('response', (r) => { if (r.status() >= 400 && !expected(r.url())) list.push(`HTTP ${r.status()}: ${r.url()}`) })
    await use({ list })
    if (list.length) await info.attach('problems', { body: list.join('\n'), contentType: 'text/plain' })
    expect(list, 'console errors / failed requests').toEqual([])
  },
})
export { expect }

export const go = async (page: Page, hash: string) => {
  // relative to baseURL, so the suite also runs against a subpath build (QA_BASE_PATH)
  await page.goto(hash)
}
/** The subsection loaded: no loading text left and no error alert. */
export const subviewLoaded = async (page: Page) => {
  const sv = page.locator('.subview')
  await expect(sv).toBeVisible()
  await expect(sv.locator('.loading')).toHaveCount(0, { timeout: 30_000 })
  await expect(sv.getByRole('alert')).toHaveCount(0)
  await expect(sv).not.toBeEmpty()
}
export const noHOverflow = async (page: Page) => {
  const o = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }))
  expect(o.sw, `page scrollWidth ${o.sw} > clientWidth ${o.cw}`).toBeLessThanOrEqual(o.cw + 1)
}
export const stat = (page: Page, name: string) =>
  page.locator('.log-stats dl > div').filter({ has: page.locator('dt', { hasText: new RegExp(`^${name}$`) }) }).locator('dd')
/** Runs / simulations totals: the "Show" toggle counts (present in every Logs layout so far). */
export const showCount = (page: Page, which: 'Runs' | 'Simulations') =>
  page.getByRole('group', { name: 'Show' }).getByRole('button', { name: new RegExp(`^${which}`) }).locator('.n')
