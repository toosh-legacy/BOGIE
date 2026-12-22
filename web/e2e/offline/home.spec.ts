import { test, expect, go, subviewLoaded } from '../fixtures'

test.describe('Home', () => {
  test('renders explanation, example 3D drive, Get started -> picker', async ({ page, problems }) => {
    void problems
    await go(page, '#/')
    await expect(page.getByRole('heading', { level: 1 })).toContainText('Design a planetary rover')
    await expect(page.getByRole('heading', { name: 'How a run works' })).toBeVisible()
    await expect(page.locator('ol.how > li')).toHaveCount(4)
    const canvas = page.locator('.home-ex canvas[aria-label="Animated 3D replay of the MuJoCo drive"]')
    await expect(canvas).toBeVisible({ timeout: 30_000 })
    const box = await canvas.boundingBox()
    expect(box!.width).toBeGreaterThan(200)
    expect(box!.height).toBeGreaterThan(120)
    await expect(page.locator('.home-ex figcaption a', { hasText: 'Open this run' })).toHaveAttribute('href', /#\/mission\/[^/]+\/run\//)
    await page.getByRole('link', { name: 'Get started' }).click()
    await expect(page).toHaveURL(/#\/missions$/)
    await expect(page.getByRole('heading', { name: 'Choose a mission' })).toBeVisible()
  })

  test('example caption link opens the replay', async ({ page, problems }) => {
    void problems
    await go(page, '#/')
    const a = page.locator('.home-ex figcaption a', { hasText: 'Open this run' })
    await a.click()
    await expect(page).toHaveURL(/#\/mission\/[^/]+\/run\//)
    await expect(page.locator('.rp-iters > li').first()).toBeVisible()
  })

  for (const [tab, name] of [['results', 'Results'], ['catalog', 'Parts catalog']] as const) {
    test(`subsection ${name} loads`, async ({ page, problems }) => {
      void problems
      await go(page, '#/')
      await page.getByRole('navigation', { name: 'Home sections' }).getByRole('link', { name }).click()
      await expect(page).toHaveURL(new RegExp(`#/home/${tab}$`))
      await subviewLoaded(page)
      await expect(page.getByRole('navigation', { name: 'Home sections' }).getByRole('link', { name })).toHaveAttribute('aria-current', 'page')
      await page.reload()
      await subviewLoaded(page)
    })
  }
})
