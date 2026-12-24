import test, { before } from 'node:test'
import assert from 'node:assert/strict'
import { PerspectiveCamera, Vector3 } from 'three'
import { createLabels, type Mark } from '../src/scene/labels.ts'

// Just enough of a page: a name is as wide as its text.
type Fake = { textContent: string, style: Record<string, string>, offsetWidth: number, offsetHeight: number, remove(): void }
before(() => {
  const createElement = (): Fake => ({ textContent: '', style: {}, get offsetWidth() { return this.textContent.length * 7 }, offsetHeight: 16, remove() {} })
  Object.assign(globalThis, { document: { createElement } })
})

const FRAME = { width: 1280, height: 720, left: 300, bottom: 60 }, STEP = 1 / 60
function stage() {
  const nodes: Fake[] = [], lens = new PerspectiveCamera(30, FRAME.width / FRAME.height, .01, 100)
  lens.position.set(0, 0, 6)
  lens.lookAt(0, 0, 0)
  lens.updateMatrixWorld()
  const labels = createLabels({ appendChild: (node: Fake) => { nodes.push(node); return node } } as unknown as HTMLElement)
  // What the page shows of each name, in the order they first came.
  const read = () => nodes.filter((_, i) => i % 2 === 0).map(({ textContent, style, offsetWidth, offsetHeight }) => {
    const [x, y] = [...(style.transform ?? '').matchAll(/(-?[\d.]+)px/g)].map(found => Number(found[1])) as [number, number]
    return { text: textContent, light: Number(style.opacity), x, y, w: offsetWidth, h: offsetHeight }
  })
  return { read, show: (marks: Mark[], seconds = STEP, snap = false) => labels.show(marks, lens, FRAME, true, seconds, snap) }
}
const around = (angle: number) => new Vector3(Math.cos(angle) * 1.08, Math.sin(angle) * 1.08, 0)
const name = (id: string, angle: number, text = id): Mark => ({ id, text, at: around(angle), beside: true })

test('a name stays where it is while its satellite moves a little', () => {
  const { read, show } = stage()
  for (let i = 0; i < 30; i++) show([name('Suncatcher M1', 0)])
  const [first] = read()
  assert.equal(first!.light, 1)
  for (let i = 0; i < 60; i++) show([name('Suncatcher M1', i / 60 * .3)])
  assert.deepEqual(read()[0], first)
})

test('names never jump or overlap while satellites go round and pass each other', () => {
  const { read, show } = stage()
  let last: ReturnType<typeof read> = [], moved = 0, shown = 0, places = new Set<string>()
  for (let i = 0; i < 3600; i++) {
    show([name('Suncatcher M1', i * .013), name('Starcloud-1', 2 - i * .011), name('edge', .9)])
    const now = read()
    now.forEach((label, k) => {
      const old = last[k]
      if (label.light > .5) { shown++; places.add(`${k} ${Math.round(label.x / 40)}`) }
      if (old && old.light > 0 && label.light > 0) {
        const step = Math.hypot(label.x - old.x, label.y - old.y)
        assert.ok(step < 16, `${label.text} jumped ${step.toFixed(0)} px in picture ${i}`)
        if (step) moved++
      }
      for (const other of now.slice(k + 1)) if (label.light > .5 && other.light > .5) {
        assert.ok(Math.abs(label.x + label.w / 2 - other.x - other.w / 2) >= (label.w + other.w) / 2
          || Math.abs(label.y + label.h / 2 - other.y - other.h / 2) >= (label.h + other.h) / 2, `${label.text} lies on ${other.text} in picture ${i}`)
      }
    })
    last = now
  }
  // The test means nothing if the names are hidden or never leave their places.
  assert.ok(shown > 3600 * 3 * .7, `shown ${shown}`)
  assert.ok(moved > 100 && places.size > 6, `moved ${moved}, places ${places.size}`)
})

test('a new text comes only after the old one has faded', () => {
  const { read, show } = stage()
  for (let i = 0; i < 30; i++) show([name('Suncatcher M1', 0)])
  const lights: number[] = []
  let last = read()[0]!
  for (let i = 0; i < 60; i++) {
    show([name('Suncatcher M1', 2.6, 'Suncatcher M1 orbit')])
    const now = read()[0]!
    if (now.text !== last.text) assert.equal(last.light, 0)
    else if (now.light) assert.ok(Math.hypot(now.x - last.x, now.y - last.y) < 16)
    lights.push(now.light)
    last = now
  }
  assert.equal(Math.min(...lights), 0)
  assert.deepEqual([last.text, last.light], ['Suncatcher M1 orbit', 1])
})

test('it asks for pictures until every name rests, also after a pause', () => {
  const { read, show } = stage(), marks = [name('Suncatcher M1', 0)]
  assert.equal(show(marks, 0), true) // the first picture after a pause has no length
  let count = 0
  while (show(marks)) assert.ok(++count < 60)
  assert.equal(read()[0]!.light, 1)
  assert.equal(show([], 0), true)
  while (show([])) assert.ok(++count < 120)
  assert.equal(read()[0]!.light, 0)
})

test('with reduced motion names are in place at once', () => {
  const { read, show } = stage()
  assert.equal(show([name('Suncatcher M1', 0)], 0, true), false)
  assert.equal(read()[0]!.light, 1)
  assert.equal(show([name('Suncatcher M1', 2.6, 'Suncatcher M1 orbit')], 0, true), false)
  assert.deepEqual([read()[0]!.text, read()[0]!.light], ['Suncatcher M1 orbit', 1])
})
