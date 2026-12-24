// The built page in Chromium and WebKit. Usage: npm run build && npm run test:browser.
// SOFTWARE=1 draws without the graphics card, as the build server does.
// Nothing here asks NOAA or CelesTrak: the feed is made up below and other addresses are blocked.
import test, { after, before } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { chromium, webkit, type Browser, type BrowserContextOptions, type BrowserType, type Page } from 'playwright'
import { preview, type PreviewServer } from 'vite'

const axe = readFileSync(new URL('../node_modules/axe-core/axe.min.js', import.meta.url), 'utf8')
const DESK = { viewport: { width: 1280, height: 720 }, reducedMotion: 'reduce' } as const
const PHONE = { viewport: { width: 390, height: 844 }, reducedMotion: 'reduce', hasTouch: true } as const
const SLOW = { timeout: 30_000 } // drawing without a graphics card takes its time
let server: PreviewServer, address = ''

before(async () => {
  server = await preview({ root: new URL('..', import.meta.url).pathname, logLevel: 'error', preview: { port: process.env.SOFTWARE ? 4181 : 4180 } })
  address = server.resolvedUrls!.local[0]!
})
after(() => server.close())

function feed(minutesAgo: number) {
  const last = Math.floor(Date.now() / 300e3) * 300e3 - minutesAgo * 60e3
  return Array.from({ length: 100 }, (_, i) => ['>=10 MeV', '>=100 MeV'].map(energy =>
    ({ time_tag: new Date(last - (99 - i) * 300e3).toISOString(), satellite: 18, flux: energy === '>=10 MeV' ? 25 : .5, energy }))).flat()
}
// `noaa` is the age of the newest measurement in minutes, or null when NOAA does not answer.
async function open(browser: Browser, options: BrowserContextOptions = DESK, noaa: number | null = null) {
  const page = await browser.newPage(options), errors: string[] = [], outside: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.route(url => !url.href.startsWith(new URL(address).origin) && url.protocol.startsWith('http'), route => {
    const { host } = new URL(route.request().url())
    outside.push(host)
    return host === 'services.swpc.noaa.gov' && noaa !== null
      ? route.fulfill({ json: feed(noaa), headers: { 'access-control-allow-origin': '*' } }) : route.abort()
  })
  await page.goto(address)
  await page.waitForFunction(() => document.querySelector('#clock')?.textContent, undefined, SLOW)
  return { page, errors, outside }
}
// The scene is up, or the page says why it is not.
const settled = (page: Page) => page.waitForFunction(() =>
  document.querySelectorAll('#marks span').length || !document.querySelector<HTMLElement>('#notice')!.hidden, undefined, SLOW)
async function audit(page: Page, what: string) {
  await page.evaluate(axe)
  const found = await page.evaluate(async () => {
    const { violations } = await (window as unknown as { axe: { run(): Promise<{ violations: { id: string, nodes: { target: unknown }[] }[] }> } }).axe.run()
    return violations.map(({ id, nodes }) => `${id}: ${nodes.map(({ target }) => target).join(', ')}`)
  })
  assert.deepEqual(found, [], what)
}
const text = async (page: Page, selector: string) => (await page.textContent(selector))!
const seek = (page: Page, minute: number) => page.locator('#plot input').evaluate((input: HTMLInputElement, value) => {
  input.value = String(value)
  input.dispatchEvent(new Event('input'))
}, minute)
const says = (page: Page, words: string) => page.waitForFunction(wanted => document.querySelector('#say')!.textContent!.includes(wanted), words, SLOW)

async function withBrowser(type: BrowserType, args: string[], run: (browser: Browser) => Promise<void>) {
  const browser = await type.launch({ args })
  try { await run(browser) } finally { await browser.close() }
}

for (const [name, type] of [['Chromium', chromium], ['WebKit', webkit]] as const) {
  const args = type === chromium ? process.platform === 'darwin' && !process.env.SOFTWARE ? ['--use-angle=metal', '--enable-gpu'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : []

  test(`${name}: every view, the storms, the keyboard and axe`, () => withBrowser(type, args, async browser => {
    const { page, errors, outside } = await open(browser)
    await settled(page)
    for (const [view, title, words] of [['ride', 'One solar storm', 'Suncatcher M1 is'], ['goes', 'One solar storm', 'Storm level reached'],
      ['helios', 'Three observers', 'The path drawn here is typical. It does not start at this flare.'], ['earth', 'One solar storm', 'Storm level reached']] as const) {
      await page.locator(`#views [data-value=${view}]`).click()
      await seek(page, 1420)
      await says(page, words)
      assert.match(await text(page, '#title'), new RegExp(title))
      await audit(page, view)
    }
    assert.equal(await text(page, '#flux'), '8,800 pfu')
    assert.match(await text(page, '#clock'), /28 Oct 2003, 23:40 UTC/)
    await page.locator('#plot input').focus()
    await page.keyboard.press('ArrowRight')
    await page.waitForFunction(() => document.querySelector('#clock')!.textContent!.includes('23:45'), undefined, SLOW)
    for (const [storm, year] of [['2000', '2000'], ['2017', '2017']] as const) {
      await page.locator(`#storms [data-value="${storm}"]`).click()
      await page.waitForFunction(wanted => document.querySelector('#clock')!.textContent!.includes(wanted), year, SLOW)
    }
    assert.deepEqual(errors, [])
    assert.deepEqual(outside, [], 'past storms ask nobody')
  }))

  test(`${name}: phone width`, () => withBrowser(type, args, async browser => {
    const { page, errors } = await open(browser, PHONE)
    await settled(page)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390, 'no sideways scrolling')
    await audit(page, 'phone')
    await page.locator('#plot').scrollIntoViewIfNeeded()
    const box = (await page.locator('#plot').boundingBox())!, earlier = await text(page, '#clock')
    await page.mouse.click(box.x + 300, box.y + 100)
    await page.waitForFunction(old => document.querySelector('#clock')!.textContent !== old, earlier, SLOW)
    assert.deepEqual(errors, [])
  }))

  test(`${name}: live data, late data and no network`, () => withBrowser(type, args, async browser => {
    const live = await open(browser, DESK, 5)
    await live.page.locator('#storms [data-value=live]').click()
    await says(live.page, 'GOES-18 measured 25 pfu')
    await says(live.page, 'above alert level')
    assert.match(await text(live.page, '#note'), /CelesTrak did not answer/) // it is blocked here
    const late = await open(browser, DESK, 95)
    await late.page.locator('#storms [data-value=live]').click()
    await says(late.page, 'The live data is late')

    const { page, errors } = await open(browser)
    await settled(page)
    await page.context().setOffline(true)
    await page.locator('#storms [data-value=live]').click()
    await says(page, 'live proton data is not available right now')
    await page.locator('#storms [data-value="2003"]').click()
    await page.locator('#views [data-value=ride]').click()
    await seek(page, 1405)
    await says(page, 'In the proton stream'.toLowerCase())
    assert.deepEqual([...live.errors, ...late.errors, ...errors], [])
  }))
}

test('Chromium: without WebGL the timeline still works', () => withBrowser(chromium, ['--disable-gpu', '--disable-3d-apis'], async browser => {
  const { page, errors } = await open(browser)
  await page.locator('#notice').waitFor()
  assert.match(await text(page, '#notice'), /needs WebGL 2/)
  await seek(page, 1420)
  await page.waitForFunction(() => document.querySelector('#flux')!.textContent === '8,800 pfu', undefined, SLOW)
  await audit(page, 'no WebGL')
  assert.deepEqual(errors, [])
}))

test('the link has a picture and a description', () => {
  const html = readFileSync(new URL('../dist/index.html', import.meta.url), 'utf8'), picture = readFileSync(new URL('../dist/share.jpg', import.meta.url))
  assert.match(html, /property="og:image" content="https:\/\/pawelmical\.me\/helios-space-weather\/share\.jpg"/)
  assert.match(html, /property="og:title"/)
  assert.match(html, /property="og:description"/)
  assert.deepEqual([...picture.subarray(0, 2)], [0xff, 0xd8])
  assert.ok(picture.length < 1e6)
})
