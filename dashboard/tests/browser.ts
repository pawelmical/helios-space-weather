// The built page in Chromium and WebKit. Usage: npm run build && npm run test:browser.
// SOFTWARE=1 draws without the graphics card, as the build server does.
// Nothing here asks NOAA or CelesTrak: the feed is made up below and other addresses are blocked.
import test, { after, before } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { chromium, webkit, type Browser, type BrowserContextOptions, type BrowserType, type Page } from 'playwright'
import { preview, type PreviewServer } from 'vite'
import { BROKEN, laboratory, type Spot } from './laboratory.ts'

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
async function open(browser: Browser, options: BrowserContextOptions = DESK, noaa: number | null = null, broken?: keyof typeof BROKEN) {
  const page = await browser.newPage(options), errors: string[] = [], outside: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.route(url => !url.href.startsWith(new URL(address).origin) && url.protocol.startsWith('http'), route => {
    const { host } = new URL(route.request().url())
    outside.push(host)
    return host === 'services.swpc.noaa.gov' && noaa !== null
      ? route.fulfill({ json: feed(noaa), headers: { 'access-control-allow-origin': '*' } }) : route.abort()
  })
  await page.addInitScript(laboratory, broken ? BROKEN[broken] : null)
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

const argsOf = (type: BrowserType) => type !== chromium ? [] : process.platform === 'darwin' && !process.env.SOFTWARE
  ? ['--use-angle=metal', '--enable-gpu'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
const apart = (a: Spot[], b: Spot[]) => Math.max(...a.map(([x, y], i) => Math.hypot(x - b[i]![0], y - b[i]![1])))
const MOVING = { viewport: DESK.viewport } as const
const LOWER = '#panel { padding-bottom: 29px !important }' // the picture loses 19 px, as with one more line of text

async function withBrowser(type: BrowserType, args: string[], run: (browser: Browser) => Promise<void>) {
  const browser = await type.launch({ args })
  try { await run(browser) } finally { await browser.close() }
}

for (const [name, type] of [['Chromium', chromium], ['WebKit', webkit]] as const) {
  const args = argsOf(type)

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

for (const [name, type] of [['Chromium', chromium], ['WebKit', webkit]] as const) {
  test(`${name}: a broken pixel does not darken the picture`, () => withBrowser(type, argsOf(type), async browser => {
    const kinds = Object.keys(BROKEN) as (keyof typeof BROKEN)[]
    const [whole, ...others] = await Promise.all([undefined, ...kinds].map(async broken => {
      const { page } = await open(browser, DESK, null, broken)
      await settled(page)
      return page.evaluate(() => ({ broken: window.lab.broken, pictures: window.lab.pictures }))
    }))
    const usual = whole!.pictures.at(-1)!.light
    assert.ok(usual > 2 && !whole!.broken)
    others.forEach(({ broken, pictures }, i) => {
      assert.ok(broken > 0, `${kinds[i]}: the shader was not changed`)
      assert.ok(pictures.every(({ saving }) => saving === '0'), 'the glow is on')
      for (const { light } of pictures) assert.ok(light > usual * .8, `${kinds[i]}: light ${light} instead of ${usual}`)
    })
  }))

  test(`${name}: no black picture in the live view`, () => withBrowser(type, argsOf(type), async browser => {
    const { page, errors } = await open(browser, MOVING, 5, 'rounding')
    await settled(page)
    await page.locator('#storms [data-value=live]').click()
    await says(page, 'GOES-18 measured 25 pfu')
    await page.waitForTimeout(8000)
    const { broken, pictures } = await page.evaluate(() => ({ broken: window.lab.broken, pictures: window.lab.pictures }))
    assert.ok(broken > 0 && pictures.length > 8 && pictures[0]!.saving === '0')
    assert.deepEqual(pictures.filter(({ light }) => light < 1), [])
    assert.deepEqual(errors, [])
  }))

  test(`${name}: a change of quality does not move the camera`, () => withBrowser(type, argsOf(type), async browser => {
    const { page } = await open(browser, MOVING)
    await settled(page)
    await page.locator('#scene').press('Home') // ends the opening
    const changes = await page.evaluate(async () => {
      const { lab } = window, scene = document.querySelector('#scene')!, found: { move: number, near: number }[] = []
      lab.hold()
      await lab.painted()
      const first = lab.pictures.length
      const move = (i: number) => Math.hypot(...lab.pictures[i]!.eye.map((value, k) => value - lab.pictures[i - 1]!.eye[k]!))
      // 30 pictures a second while the user keeps turning the globe.
      for (let i = 0; i < 200; i++) {
        if (i % 15 === 0) scene.dispatchEvent(new KeyboardEvent('keydown', { key: i % 30 ? 'ArrowLeft' : 'ArrowRight' }))
        lab.step(1000 / 30)
      }
      for (let i = first + 2; i < lab.pictures.length - 1; i++) {
        if (lab.pictures[i]!.saving !== lab.pictures[i - 1]!.saving) found.push({ move: move(i), near: Math.max(move(i - 1), move(i + 1)) })
      }
      return found
    })
    assert.ok(changes.length >= 2, `${changes.length} changes of quality`)
    for (const { move, near } of changes) assert.ok(near > 0 && move < near * 1.5, `the camera moved by ${move} in one picture and by ${near} in the ones beside it`)
  }))

  test(`${name}: paused, a lower picture moves softly and ends in the right place. A lost context keeps the turn`, () => withBrowser(type, argsOf(type), async browser => {
    const { page } = await open(browser, MOVING)
    await settled(page)
    await page.locator('#scene').press('Home')
    await page.locator('#play').click()
    await seek(page, 1420)
    const rest = () => page.evaluate(() => { let i = 0; while (window.lab.step(1000 / 60) && i++ < 900); return i })
    await page.evaluate(() => { window.lab.hold(); return window.lab.painted() })
    assert.ok(await rest() < 900, 'the page rests')
    const before = await page.evaluate(() => window.lab.spots())
    await page.addStyleTag({ content: LOWER })
    await page.evaluate(() => window.lab.painted())
    const after = await page.evaluate(() => window.lab.spots())
    assert.ok(apart(before, after) < 1, `moved by ${apart(before, after)} px at once`)
    const pictures = await rest()
    assert.ok(pictures > 10 && pictures < 900, `${pictures} pictures until it rests`)

    const { page: fresh } = await open(browser)
    await settled(fresh)
    await fresh.addStyleTag({ content: LOWER })
    await seek(fresh, 1420)
    await fresh.evaluate(() => window.lab.painted())
    const heights = await Promise.all([page, fresh].map(one => one.evaluate(() => document.querySelector('#scene')!.clientHeight)))
    assert.equal(heights[0], heights[1])
    const goal = await fresh.evaluate(() => window.lab.spots()), end = await page.evaluate(() => window.lab.spots())
    assert.ok(apart(goal, end) < 1.5, `ends ${apart(goal, end)} px from the place of a new page`)

    for (let i = 0; i < 3; i++) await fresh.locator('#scene').press('ArrowRight')
    await fresh.evaluate(() => window.lab.painted())
    const turned = await fresh.evaluate(() => window.lab.eye())
    await fresh.evaluate(async () => {
      const lose = document.querySelector<HTMLCanvasElement>('#scene')!.getContext('webgl2')!.getExtension('WEBGL_lose_context')!
      lose.loseContext()
      await new Promise(done => setTimeout(done, 500))
      window.lab.pictures.length = 0
      lose.restoreContext()
    })
    await fresh.waitForFunction(() => window.lab.pictures.length && document.querySelector<HTMLElement>('#notice')!.hidden, undefined, SLOW)
    const back = await fresh.evaluate(() => window.lab.eye())
    assert.ok(Math.hypot(...back.map((value, i) => value - turned[i]!)) < .01, `the camera was at ${turned} and is at ${back}`)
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
