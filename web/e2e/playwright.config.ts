import { defineConfig, devices } from '@playwright/test'
import { copyFileSync, cpSync, existsSync, mkdirSync, rmSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { tmpdir } from 'node:os'

/* E2E QA. Serves the built site (npm run build first) on 127.0.0.1:4190 and `rover-sim serve` on
 * 127.0.0.1:8790 against a COPY of runs/studio.sqlite (never the real DB).
 *   live    project: the page talks to :8790 (localStorage bogie-api)
 *   offline project: the page talks to :8797, where nothing listens (server down; override with QA_DEAD_PORT)
 * QA_DIR (default <tmp>/bogie-qa) receives the HTML report, screenshots and the scratch DB. */
const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, '..', '..')
export const QA_DIR = process.env.QA_DIR ?? join(tmpdir(), 'bogie-qa')
export const QA_DB = join(QA_DIR, 'studio.sqlite')
if (!process.env.BOGIE_QA_DB_READY) {
  mkdirSync(QA_DIR, { recursive: true })
  if (!process.env.QA_KEEP_DB || !existsSync(QA_DB)) copyFileSync(join(root, 'runs', 'studio.sqlite'), QA_DB)
  // serve a frozen copy of the build so a concurrent `npm run build` cannot change files mid-run
  rmSync(join(QA_DIR, 'dist'), { recursive: true, force: true })
  cpSync(join(root, 'web', 'dist'), join(QA_DIR, 'dist'), { recursive: true })
  process.env.BOGIE_QA_DB_READY = '1'
  process.env.QA_DB = QA_DB
}
const roverSim = join(root, '.venv', process.platform === 'win32' ? 'Scripts/rover-sim.exe' : 'bin/rover-sim')

const gl = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']

export default defineConfig<{ api: string }>({
  testDir: '.',
  outputDir: join(QA_DIR, 'artifacts'),
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [['list'], ['html', { outputFolder: join(QA_DIR, 'report'), open: 'never' }]],
  use: {
    baseURL: 'http://127.0.0.1:4190/',
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
    launchOptions: { args: gl },
  },
  projects: [
    { name: 'offline', testMatch: /offline\/.*\.spec\.ts/, use: { api: `http://127.0.0.1:${process.env.QA_DEAD_PORT ?? 8797}`, ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 }, launchOptions: { args: gl } } },
    { name: 'live', testMatch: /live\/.*\.spec\.ts/, use: { api: 'http://127.0.0.1:8790', ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 }, launchOptions: { args: gl } } },
  ],
  webServer: [
    { command: `npx vite preview --host 127.0.0.1 --port 4190 --strictPort --bypass-lock --outDir "${join(QA_DIR, 'dist')}"`, url: 'http://127.0.0.1:4190/', cwd: join(root, 'web'), reuseExistingServer: false, timeout: 60_000 },
    { command: `"${roverSim}" serve --port 8790 --db "${QA_DB}"`, url: 'http://127.0.0.1:8790/api/health', cwd: root, reuseExistingServer: false, timeout: 120_000 },
  ],
})
