// Pictures of every view at four widths, saved in screenshots/ (not in git).
// Usage: npm run screenshots [-- address], with the page already served.
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright'

const ADDRESS = process.argv[2] ?? 'http://localhost:4173/helios-space-weather/'
const FOLDER = new URL('../screenshots/', import.meta.url).pathname
const SIZES = [[390, 844], [768, 1024], [1280, 800], [1440, 900]] as const
const VIEWS = ['earth', 'ride', 'goes', 'helios'] as const
const MINUTE = '1420' // 28 October 2003, 23:40 UTC

mkdirSync(FOLDER, { recursive: true })
const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu'] })
const problems: string[] = []
await Promise.all(SIZES.map(async ([width, height]) => {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1, reducedMotion: 'reduce' })
  page.on('console', message => { if (['error', 'warning'].includes(message.type()) && !message.text().includes('preloaded')) problems.push(`${width}: ${message.text()}`) })
  page.on('pageerror', error => problems.push(`${width}: ${error.message}`))
  await page.goto(ADDRESS)
  await page.waitForFunction(() => document.querySelectorAll('#marks span').length > 0, undefined, { timeout: 30e3 })
  await page.locator('#plot input').evaluate((input: HTMLInputElement, minute) => {
    input.value = minute
    input.dispatchEvent(new Event('input'))
  }, MINUTE)
  for (const view of VIEWS) {
    await page.locator(`#views [data-value=${view}]`).click()
    await page.waitForTimeout(500)
    await page.screenshot({ path: `${FOLDER}${width}-${view}.png`, fullPage: width < 900, clip: width < 900 ? undefined : { x: 0, y: 0, width, height } })
  }
  await page.close()
}))
await browser.close()
console.log(`Saved in ${FOLDER}`)
if (problems.length) { console.error(problems.join('\n')); process.exitCode = 1 }
