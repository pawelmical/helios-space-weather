import test from 'node:test'
import assert from 'node:assert/strict'
import { replayStart } from '../src/physics/orbit.ts'
import { createReplay, openings } from '../src/replay.ts'
import { comb, curveAt, heightOf } from '../src/ui/comb.ts'
import { near, snapshotDate, starcloud, storms, suncatcher } from './files.ts'

const series = (p10: (number | null)[]) => ({ ...Object.values(storms)[0]!, stepMinutes: 5, p10, p100: p10 })

test('heights follow the logarithm of the flux', () => {
  near(heightOf(.1), 0, 1e-9, 'bottom')
  near(heightOf(1e5), 1, 1e-9, 'top')
  near(heightOf(100) - heightOf(10), 1 / 6, 1e-9, 'one power of ten')
  assert.equal(heightOf(0), 0)
})

test('a tooth ends exactly on the curve', () => {
  const data = series([1, 10, 1000, 100, 10, 1])
  const [tooth] = comb(data, [{ from: 6, to: 21 }])
  assert.deepEqual(tooth!.points.map(({ minute }) => minute), [6, 7.5, 12.5, 17.5, 21])
  for (const { minute, height } of tooth!.points) assert.equal(height, curveAt(data, 'p10', minute))
  near(tooth!.points[2]!.height, heightOf(1000), 1e-9, 'measured value')
  assert.equal(tooth!.hot, true)
  assert.equal(comb(series([1, 2, 3, 2, 1]), [{ from: 0, to: 25 }])[0]!.hot, false)
})

test('no tooth is drawn over a gap in the data', () => {
  const teeth = comb(series([10, 10, 10, null, null, 10, 10, 10]), [{ from: 0, to: 40 }])
  assert.equal(teeth.length, 2)
  assert.ok(teeth[0]!.points.at(-1)!.minute <= 12.5 && teeth[1]!.points[0]!.minute >= 27.5)
  assert.deepEqual(comb(series([null, null, null]), [{ from: 0, to: 15 }]), [])
})

for (const [id, storm] of Object.entries(storms)) {
  test(`storm ${id}: one tooth for every pass, none for Starcloud-1`, () => {
    const run = createReplay(storm, [suncatcher, starcloud], replayStart(new Date(storm.start), snapshotDate))
    const passes = openings(run, run.flights[0]!, 60)
    assert.ok(passes.length > 100)
    assert.equal(comb(run.series, passes).length, passes.length)
    assert.deepEqual(comb(run.series, openings(run, run.flights[1]!, 60)), [])
  })
}
