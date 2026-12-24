import test from 'node:test'
import assert from 'node:assert/strict'
import { canSee, OBSERVERS, spiralWest, viewingAngle } from '../src/physics/observers.ts'
import { near, storms } from './files.ts'

// Flare positions come from the NOAA event list. Angles for L1, L4 and L5.
const expected = {
  2000: ['N22W07', 23, 56, 69],
  2003: ['S16E08', 18, 69, 54],
  2017: ['S08W83', 83, 24, 142],
} as const

test('angles between each flare and the three observers', () => {
  for (const [id, [label, ...angles]] of Object.entries(expected)) {
    const { flare } = storms[id]!.noaa
    assert.equal(flare.label, label)
    OBSERVERS.forEach((observer, i) =>
      near(viewingAngle(flare, observer.west), angles[i]!, .5, `${id} from ${observer.name}`))
  }
})

test('only L5 misses the September 2017 flare, also at the W88 position of arXiv:1902.03969', () => {
  for (const flare of [storms[2017]!.noaa.flare, { latitude: -8, west: 88 }]) {
    assert.deepEqual(OBSERVERS.map(observer => canSee(viewingAngle(flare, observer.west))), [true, true, false])
  }
})

test('the typical field line to Earth starts almost under L4', () => {
  near(spiralWest(0, 400), 61, 1, 'spiral for 400 km/s')
  assert.equal(spiralWest(1, 400), 0)
})
