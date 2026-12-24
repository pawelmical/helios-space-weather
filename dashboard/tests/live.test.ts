import test from 'node:test'
import assert from 'node:assert/strict'
import { readCurrentElements } from '../src/data/elements.ts'
import type { Snapshot } from '../src/data/files.ts'
import { parseFeed } from '../src/data/live.ts'
import { elements } from './files.ts'

const entry = (time: string, energy: string, flux: number) => ({ time_tag: `2026-12-24T${time}:00Z`, satellite: 18, energy, flux })
const feed = [
  entry('11:30', '>=10 MeV', .3), entry('11:30', '>=100 MeV', .1), entry('11:30', '>=1 MeV', 5),
  entry('11:40', '>=10 MeV', .4), entry('11:40', '>=100 MeV', .2),
]

test('the feed becomes an even grid with gaps that ends now', () => {
  const { series, latest } = parseFeed(feed, new Date('2026-12-24T11:52Z'))
  assert.deepEqual(series.p10, [.3, null, .4, null, null])
  assert.deepEqual(series.p100, [.1, null, .2, null, null])
  assert.equal(series.spacecraft, 'GOES-18')
  assert.deepEqual(latest, { time: new Date('2026-12-24T11:40Z'), p10: .4, p100: .2 })
})
test('a feed without the needed channel is an error', () => {
  assert.throws(() => parseFeed([entry('11:30', '>=1 MeV', 5)], new Date()), /no protons above 10 MeV/)
})

const snapshot: Snapshot = {
  source: 'https://example.test/{id}', retrieved: '2026-12-24T11:27Z', elements: [elements[100902]!, elements[66303]!],
}
const storage = () => {
  const values = new Map<string, string>()
  return { getItem: (key: string) => values.get(key) ?? null, setItem: (key: string, value: string) => void values.set(key, value) }
}

test('current elements are asked for at most every two hours', async context => {
  const store = storage(), start = Date.parse('2026-12-25T00:00Z')
  const fetcher = context.mock.method(globalThis, 'fetch', async (url: string) =>
    Response.json([elements[Number(url.split('/').at(-1))]]))
  assert.equal((await readCurrentElements(snapshot, store, start)).fresh, true)
  assert.equal(fetcher.mock.callCount(), 2)
  const again = await readCurrentElements(snapshot, store, start + 119 * 60e3)
  assert.deepEqual([again.fresh, again.retrieved], [true, '2026-12-25T00:00:00.000Z'])
  assert.equal(fetcher.mock.callCount(), 2)
  await readCurrentElements(snapshot, store, start + 121 * 60e3)
  assert.equal(fetcher.mock.callCount(), 4)
})

test('without CelesTrak the page uses the snapshot, says so and does not ask at once', async context => {
  context.mock.method(console, 'warn', () => {})
  const store = storage(), start = Date.parse('2026-12-25T00:00Z')
  for (const reply of [() => new Response('No GP data found'), () => new Response('', { status: 403 }), () => Response.json([])]) {
    const empty = storage()
    context.mock.method(globalThis, 'fetch', async () => reply())
    const found = await readCurrentElements(snapshot, empty, start)
    assert.deepEqual([found.fresh, found.retrieved], [false, snapshot.retrieved])
  }
  const fetcher = context.mock.method(globalThis, 'fetch', async () => { throw new TypeError('offline') })
  await readCurrentElements(snapshot, store, start)
  const calls = fetcher.mock.callCount()
  await readCurrentElements(snapshot, store, start + 10 * 60e3)
  assert.equal(fetcher.mock.callCount(), calls)
  await readCurrentElements(snapshot, store, start + 31 * 60e3)
  assert.ok(fetcher.mock.callCount() > calls)
})
