import { test, expect, go } from '../fixtures'
import type { Page } from '@playwright/test'

const focusInfo = (page: Page) =>
  page.evaluate(() => {
    const el = document.activeElement as HTMLElement | null
    if (!el || el === document.body) return null
    const cs = getComputedStyle(el)
    return { text: (el.textContent ?? '').trim().slice(0, 40), tag: el.tagName, href: el.getAttribute('href'), outline: cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0, shadow: cs.boxShadow !== 'none' }
  })

test('Tab: Home -> Get started -> mission picker, focus visible', async ({ page, problems }) => {
  void problems
  await go(page, '#/')
  let f = null
  for (let i = 0; i < 25; i++) {
    await page.keyboard.press('Tab')
    f = await focusInfo(page)
    expect(f, `focus after ${i + 1} tabs`).not.toBeNull()
    expect.soft(f!.outline || f!.shadow, `visible focus on ${f!.tag} "${f!.text}"`).toBe(true)
    if (f!.text === 'Get started') break
  }
  expect(f?.text).toBe('Get started')
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/#\/missions$/)
  await expect(page.getByRole('heading', { name: 'Choose a mission' })).toBeVisible()
  for (let i = 0; i < 30; i++) {
    await page.keyboard.press('Tab')
    f = await focusInfo(page)
    if (f?.href?.startsWith('#/mission/')) break
  }
  expect(f?.href).toMatch(/^#\/mission\//)
  expect.soft(f!.outline || f!.shadow, 'visible focus on mission card').toBe(true)
  await page.keyboard.press('Enter')
  await expect(page.getByRole('button', { name: 'Run simulation' })).toBeVisible()
})
