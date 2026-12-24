import test from 'node:test'
import assert from 'node:assert/strict'
import { replayStart } from '../src/physics/orbit.ts'
import { createReplay, openings, shelterAt, summarize } from '../src/replay.ts'
import { near, snapshotDate, starcloud, storms, suncatcher } from './files.ts'

const replay = (id: string) => {
  const storm = storms[id]!
  return createReplay(storm, [suncatcher, starcloud], replayStart(new Date(storm.start), snapshotDate))
}
// Suncatcher M1 at 66°, 60° and 56°: hours exposed and passes, on the saved orbits.
const expected = {
  2000: [[23.6, 116], [30.5, 116], [35.1, 116]],
  2003: [[21.6, 106], [27.9, 106], [32.1, 106]],
  2017: [[23.3, 115], [30.2, 115], [34.8, 116]],
} as const

for (const [id, rows] of Object.entries(expected)) {
  test(`storm ${id}: exposure shown on the page`, () => {
    const run = replay(id), [sun, star] = run.flights
    ;[66, 60, 56].forEach((edge, i) => {
      const found = summarize(run, sun!, edge)
      near(found.exposedHours, rows[i]![0], .06, `hours at ${edge}°`)
      assert.equal(found.passes, rows[i]![1])
      assert.equal(summarize(run, star!, edge).passes, 0)
    })
  })
}

test('Starcloud-1 comes within a degree of the 56° edge', () => {
  const run = replay('2003')
  const { highest } = summarize(run, run.flights[1]!, 56)
  assert.ok(highest > 55 && highest < 56, String(highest))
})

test('openings and the next change agree with each other', () => {
  const run = replay('2003'), sun = run.flights[0]!, found = openings(run, sun, 60)
  near(found.length, 4 * 30.3, 2, 'passes in four days')
  for (const { from, to } of found.slice(1, 20)) {
    const before = shelterAt(sun, from - 5, 60), inside = shelterAt(sun, from + .1, 60)
    assert.equal(before.open, false)
    near(before.change!, 5, .4, 'minutes to the pass')
    assert.equal(inside.open, true)
    near(inside.change!, to - from, .4, 'minutes to the end of the pass')
  }
  assert.ok(shelterAt(sun, run.minutes - 1, 60).change, 'known at the end of the storm')
  assert.deepEqual(shelterAt(run.flights[1]!, 0, 60), { open: false, change: null })
})
