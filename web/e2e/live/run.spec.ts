import { execFileSync } from 'node:child_process'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { test, expect, go, showCount, stat } from '../fixtures'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..')
const py = join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
const sql = (q: string, ...args: string[]) =>
  JSON.parse(execFileSync(py, ['-c', 'import sqlite3,json,sys;c=sqlite3.connect(sys.argv[1]);print(json.dumps(c.execute(sys.argv[2],sys.argv[3:]).fetchall()))', process.env.QA_DB!, q, ...args], { encoding: 'utf8' })) as unknown[][]

const MID = process.env.QA_MISSION ?? 'titan_dunes_v1'

test.describe('Live (rover-sim serve on :8790, scratch DB)', () => {
  test('picker uses the server: missions with chips; live hint', async ({ page, problems }) => {
    void problems
    await go(page, '#/missions')
    await expect(page.locator('.mcards > li')).toHaveCount(14)
    await go(page, `#/mission/${MID}`)
    await expect(page.locator('.mhead-a .fine', { hasText: 'saved to SQLite' })).toBeVisible()
    await expect(page.locator('.mhead-a .fine', { hasText: 'Live runs need' })).toHaveCount(0)
  })

  test('Run simulation streams iterations to a stop reason and is saved', async ({ page, problems }) => {
    test.setTimeout(16 * 60_000)
    void problems
    const before = Number(sql('select count(*) from runs')[0][0])
    await go(page, `#/mission/${MID}`)
    const t0 = Date.now()
    await page.getByRole('button', { name: 'Run simulation' }).click()
    await expect(page).toHaveURL(new RegExp(`#/mission/${MID}/run/[^/]+$`), { timeout: 30_000 })
    const runId = decodeURIComponent(page.url().split('/run/')[1])
    console.log('run id', runId)

    // iteration 0: random start
    const rows = page.locator('.rp-iters > li.rp-row:not(.pending)')
    await expect(rows.first()).toBeVisible({ timeout: 120_000 })
    console.log('start after', (Date.now() - t0) / 1000, 's')
    await expect(rows.first().locator('.st-badge')).toHaveText('Random start')
    await expect(page.locator('.rp-summary .rp-live')).toBeVisible()

    // iteration 1: surrogate + critic cards, predicted interval, simulated result, winner
    await expect(rows.nth(1)).toBeVisible({ timeout: 180_000 })
    console.log('iter 1 after', (Date.now() - t0) / 1000, 's')
    const r1 = rows.nth(1)
    const sur = r1.locator('.rp-card.r-surrogate')
    const cri = r1.locator('.rp-card.r-critic')
    await expect(cri).toBeVisible()
    await expect.soft(sur, 'surrogate card (needs a trained model)').toBeVisible()
    if (await sur.count()) {
      await expect(sur.locator('.rp-nums')).toContainText(/pred -?\d+\.\d\d\s*\[-?\d+\.\d\d–-?\d+\.\d\d\]/)
      await expect(sur.locator('.rp-nums b')).toHaveText(/^-?\d+\.\d{3}$/)
    }
    await expect(cri.locator('.rp-nums b')).toHaveText(/^-?\d+\.\d{3}$/)
    await expect(cri.locator('.rp-out')).not.toBeEmpty()
    const winners = await r1.locator('.rp-card.won').count()
    console.log('iter1 winners marked', winners)

    // drive animation canvas + toggling surrogate / critic
    await expect(page.locator('.rp-stage canvas[aria-label="Animated 3D replay of the MuJoCo drive"]')).toBeVisible({ timeout: 180_000 })
    if (await sur.count()) {
      await sur.click()
      await expect(sur).toHaveAttribute('aria-pressed', 'true')
      await expect(page.locator('.rp-caption .st-badge')).toHaveText('Surrogate')
    }
    await cri.click()
    await expect(cri).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.rp-caption .st-badge')).toHaveText('Critic')
    await expect(page.locator('.rp-stage canvas, .rp-stage .sd3-ph').first()).toBeVisible()

    // stop reason
    const status = page.locator('.rp-summary > div').filter({ has: page.locator('dt', { hasText: 'Status' }) }).locator('dd')
    // progress log: drives ready in the page vs drives stored by the server
    const finished = /Converged|iteration limit|No untried change/
    for (let k = 0; k < 40 && !finished.test(await status.innerText()); k++) {
      const ui = await page.locator('.rp-iters .rp-drive.d-ready').count()
      const db = sql('select count(*), sum(drive is not null) from iterations where run_id=?', runId)[0]
      const st = sql('select status from runs where id=?', runId)[0][0]
      console.log(`t=${Math.round((Date.now() - t0) / 1000)}s status="${await status.innerText()}" ui drives ready=${ui} db entries=${db[0]} db drives=${db[1]} db status=${st}`)
      await page.waitForTimeout(20_000)
    }
    await expect(status).toHaveText(finished, { timeout: 60_000 })
    const nIt = await rows.count()
    console.log('done after', (Date.now() - t0) / 1000, 's;', nIt, 'rows; status', await status.innerText())
    expect(nIt).toBeGreaterThanOrEqual(2)
    expect(nIt).toBeLessThanOrEqual(11)
    await page.screenshot({ path: test.info().outputPath('live-run-done.png'), fullPage: true })

    // SQLite
    expect(Number(sql('select count(*) from runs')[0][0])).toBe(before + 1)
    const row = sql('select status, stop_reason, n_iterations, mission from runs where id=?', runId)[0]
    expect(row?.[0]).toBe('done')
    expect(row?.[3]).toBe(MID)
    expect(row?.[2]).toBe(nIt - 1)
    const its = Number(sql('select count(*) from iterations where run_id=?', runId)[0][0])
    expect(its).toBeGreaterThanOrEqual(nIt)

    // Logs
    await go(page, `#/logs?mission=${MID}`)
    await expect(page.locator('.work-head .lede')).toContainText('SQLite')
    await expect(page.locator(`table.runs-t a[href="#/mission/${MID}/run/${runId}"]`)).toBeVisible()
    const dbRuns = Number(sql('select count(*) from runs where mission=?', MID)[0][0])
    await expect(showCount(page, 'Runs')).toHaveText(String(dbRuns))
    await expect(showCount(page, 'Simulations')).toHaveText(String(Number(sql('select count(*) from iterations i join runs r on r.id=i.run_id where r.mission=?', MID)[0][0])))
    // reload the replay from the store
    await page.locator(`table.runs-t a[href="#/mission/${MID}/run/${runId}"]`).click()
    await expect(page.locator('.rp-iters > li.rp-row')).toHaveCount(nIt)
    // the replay streams every stored drive before "done" (slow under software WebGL)
    await expect(status).toHaveText(/Converged|iteration limit|No untried change/, { timeout: 90_000 })
  })

  test('Logs live: totals match SQLite; filters work against the server', async ({ page, problems }) => {
    void problems
    await go(page, '#/logs')
    await expect(page.locator('.work-head .lede')).toContainText('SQLite')
    await expect(showCount(page, 'Runs')).toHaveText(String(Number(sql('select count(*) from runs')[0][0])))
    await expect(showCount(page, 'Simulations')).toHaveText(String(Number(sql('select count(*) from iterations')[0][0])))
    await page.getByRole('combobox', { name: 'Round won by' }).selectOption('critic')
    const want = Number(sql("select count(*) from iterations where idx>0 and role='critic' and won=1")[0][0])
    await expect(stat(page, 'Critic won')).toContainText(String(want))
    await expect(stat(page, 'Surrogate won')).toContainText(/^0/)
  })
})
