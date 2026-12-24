// Pictures of every view at five widths, saved in screenshots/after/ (not in git).
// Usage: npm run screenshots [-- address], with the page already served.
import { mkdirSync } from 'node:fs'
import { chromium, type Page } from 'playwright'

const ADDRESS = process.argv[2] ?? 'http://localhost:4173/helios-space-weather/'
const FOLDER = new URL('../screenshots/after/', import.meta.url).pathname
const SIZES = [[390, 844], [768, 1024], [1024, 768], [1280, 720], [1440, 900]] as const
const VIEWS = ['earth', 'ride', 'goes', 'helios'] as const
// Minutes of the October 2003 replay, on the saved orbits.
const MINUTE = 1420 // 28 October, 23:40 UTC
const MOMENTS = { 'stream-north': 1405, 'stream-south': 1455, 'back-in-shelter': 1470 }

mkdirSync(FOLDER, { recursive: true })
const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu'] })
const problems: string[] = []

async function open(width: number, height: number, reducedMotion: 'reduce' | 'no-preference') {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1, reducedMotion })
  page.on('console', message => { if (['error', 'warning'].includes(message.type()) && !message.text().includes('preloaded')) problems.push(`${width}: ${message.text()}`) })
  page.on('pageerror', error => problems.push(`${width}: ${error.message}`))
  await page.goto(ADDRESS)
  await page.waitForFunction(() => document.querySelectorAll('#marks span').length > 0, undefined, { timeout: 30e3 })
  await page.waitForLoadState('networkidle') // the sharp maps
  return page
}
const seek = (page: Page, minute: number) => page.locator('#plot input').evaluate((input: HTMLInputElement, value) => {
  input.value = String(value)
  input.dispatchEvent(new Event('input'))
}, minute)
const save = (page: Page, name: string) => page.screenshot({ path: `${FOLDER}${name}.png`, fullPage: page.viewportSize()!.width < 900 })

await Promise.all(SIZES.map(async ([width, height]) => {
  const page = await open(width, height, 'reduce')
  await seek(page, MINUTE)
  for (const view of VIEWS) {
    await page.locator(`#views [data-value=${view}]`).click()
    await page.waitForTimeout(500)
    await save(page, `${width}-${view}`)
  }
  await page.close()
}))
// The snow only falls when motion is allowed. The replay is paused, so each moment stays exact.
await Promise.all(([[1440, 900], [390, 844]] as const).map(async ([width, height]) => {
  const page = await open(width, height, 'no-preference')
  await page.locator('#views [data-value=ride]').click()
  await page.waitForTimeout(3500)
  await page.locator('#play').click()
  for (const [name, minute] of Object.entries(MOMENTS)) {
    await seek(page, minute)
    await page.waitForTimeout(2500)
    await save(page, `${width}-ride-${name}`)
  }
  await page.close()
}))
await browser.close()
console.log(`Saved in ${FOLDER}`)
if (problems.length) { console.error(problems.join('\n')); process.exitCode = 1 }
