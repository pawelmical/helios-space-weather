import test from 'node:test'
import assert from 'node:assert/strict'
import { latitudeTrack, measureExposure } from '../src/physics/exposure.ts'
import { aboveAlertLevel, minutesIn, sampleAt, stormLevel, type Channel } from '../src/physics/flux.ts'
import { replayStart } from '../src/physics/orbit.ts'
import { near, snapshotDate, starcloud, storms, suncatcher } from './files.ts'

// Start above 10 pfu, then time and size of both peaks.
const expected = {
  2000: ['2000-07-14T10:45Z', '2000-07-15T12:30Z', 24000, '2000-07-14T16:20Z', 408],
  2003: ['2003-10-28T12:15Z', '2003-10-29T06:15Z', 29500, '2003-10-29T00:15Z', 186],
  2017: ['2017-09-10T16:35Z', '2017-09-11T11:40Z', 1333, '2017-09-10T22:20Z', 61.5],
} as const

for (const [id, [onset, time10, pfu10, time100, pfu100]] of Object.entries(expected)) {
  test(`storm ${id}: samples give the published start and peaks`, () => {
    const storm = storms[id]!, start = Date.parse(storm.start)
    assert.equal(minutesIn(storm), 4 * 1440)
    assert.equal(storm.p100.length, storm.p10.length)
    assert.ok([...storm.p10, ...storm.p100].every(value => value === null || value >= 0))
    const time = (index: number) => new Date(start + index * 300e3).toISOString().slice(0, 16) + 'Z'
    const first = storm.p10.findIndex((_, i) => [0, 1, 2].every(k => (storm.p10[i + k] ?? 0) >= 10))
    assert.equal(time(first), onset)
    assert.equal(storm.onset, onset)
    const checks: [Channel, 'peak10' | 'peak100', string, number][] =
      [['p10', 'peak10', time10, pfu10], ['p100', 'peak100', time100, pfu100]]
    for (const [channel, key, when, pfu] of checks) {
      const top = Math.max(...storm[channel].map(value => value ?? 0))
      near(top, pfu, pfu * .002, channel)
      assert.equal(time(storm[channel].indexOf(top)), when)
      assert.deepEqual(storm[key], { time: when, pfu: top })
    }
  })
}

test('samples and the storm scale', () => {
  const storm = storms[2003]!
  assert.equal(sampleAt(storm, 'p10', 4), storm.p10[0])
  assert.equal(sampleAt(storm, 'p10', 5), storm.p10[1])
  assert.throws(() => sampleAt(storm, 'p10', 5760), RangeError)
  assert.equal(aboveAlertLevel(storm, 734), false)
  assert.equal(aboveAlertLevel(storm, 735), true)
  assert.deepEqual([9.9, 10, 99, 100, 29500, 1e5, 1e7].map(stormLevel), [0, 1, 1, 2, 4, 5, 5])
})

test('October 2003 on today\'s orbits at the 60° edge', () => {
  const storm = storms[2003]!, step = 20
  const start = replayStart(new Date(storm.start), snapshotDate)
  const measure = (orbit: typeof suncatcher) => measureExposure(
    latitudeTrack(orbit, start, 4 * 86400 / step, step), step, 60, seconds => aboveAlertLevel(storm, seconds / 60))
  const sun = measure(suncatcher), star = measure(starcloud)
  near(sun.hours, 84, 1, 'hours above alert level')
  near(sun.exposedHours, 28, 1, 'hours exposed')
  near(sun.passes, 106, 1, 'passes')
  assert.equal(star.passes, 0)
})
