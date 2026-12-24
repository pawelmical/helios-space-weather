// The picture that links show, 1200 x 630, saved as public/share.jpg. The page itself draws it: the
// camera on its way into the Suncatcher view, on a stepped clock, so the frame is always the same.
// Usage: npm run share-picture [-- minute frame file], with the page already served on port 4173.
import { chromium } from 'playwright'

const [minute = '1402', frame = '25', file = new URL('../public/share.jpg', import.meta.url).pathname] = process.argv.slice(2)
const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu'] })
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } })
await page.goto('http://localhost:4173/helios-space-weather/')
await page.waitForFunction(() => document.querySelectorAll('#marks span').length > 0)
await page.waitForLoadState('networkidle') // the sharp maps
await page.mouse.move(3, 3) // ends the opening
await page.locator('#play').click()
await page.addStyleTag({ content: `
  #app { display: block; position: fixed; inset: 0; background: #000; z-index: 9 }
  #space { position: absolute; inset: 0 -210px 0 0 } /* moves the middle of the scene to the right */
  #panel, #satellites, #observers, #marks { display: none }
  #space::after { height: 100%; background: radial-gradient(ellipse 620px 400px at 210px 74%, #000d 35%, #0000) }
  #views { visibility: hidden; height: 150px } /* lifts the scene */
  #head { position: absolute; inset: auto auto 48px 56px; width: 470px; padding: 0 }
  h1 { font-size: 60px; line-height: 1.02; margin-bottom: 20px }
  #say { position: absolute; left: -56px; width: 2px; max-width: none; font-size: 0 } /* almost no text column in the scene, but the camera leans */
  #head::after { content: 'Real solar proton storms on the orbits of Suncatcher M1 and Starcloud-1.\\A Measured data, illustrative picture.'; white-space: pre-line; font-size: 25px; line-height: 1.4; color: #dfe7ed }` })
await page.locator('#plot input').evaluate((input: HTMLInputElement, value) => {
  input.step = '1'
  input.value = value
  input.dispatchEvent(new Event('input'))
}, minute)
await page.waitForTimeout(1500)
await page.evaluate(() => {
  let now = performance.now(), queue: FrameRequestCallback[] = []
  window.requestAnimationFrame = call => queue.push(call)
  window.cancelAnimationFrame = () => { queue = [] }
  Object.assign(window, { stepFrame() {
    now += 1000 / 60
    const due = queue
    queue = []
    for (const call of due) call(now)
  } })
})
await page.waitForTimeout(100)
await page.evaluate(count => {
  document.querySelector<HTMLElement>('#views [data-value=ride]')!.click()
  for (let i = 0; i < count; i++) (window as unknown as { stepFrame(): void }).stepFrame()
}, Number(frame))
await page.screenshot({ path: file, type: 'jpeg', quality: 86 })
await browser.close()
console.log(file)
