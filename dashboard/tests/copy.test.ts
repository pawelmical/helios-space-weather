import test from 'node:test'
import assert from 'node:assert/strict'
import * as copy from '../src/ui/copy.ts'
import { storms } from './files.ts'

const quiet = { hours: 80, exposedHours: 0, passes: 0, share: 0, highest: 45 }

test('the story follows the measured storm', () => {
  const storm = storms[2003]!, tell = (at: string, value: number | null) => copy.story(storm, new Date(at), value, quiet)
  assert.match(tell('2003-10-28T11:00Z', 3), /flux is still low/)
  assert.match(tell('2003-10-28T14:20Z', 900), /^Storm level reached 2 h 5 min ago\..*still to come/)
  assert.match(tell('2003-10-30T00:00Z', 900), /past its peak.*Starcloud-1 stays under the shield/)
  assert.match(tell('2003-10-31T23:00Z', 9), /dropped below storm level/)
  assert.match(tell('2003-10-30T00:00Z', null), /no measurement/)
})

test('live text gives the time of the measurement and admits late data', () => {
  const latest = { time: new Date('2026-12-24T12:20Z'), p10: .22 }
  assert.equal(copy.liveStory(latest, 'GOES-18', new Date('2026-12-24T12:29Z'), 30),
    'GOES-18 measured 0.22 pfu at 12:20 UTC, 9 min ago. That is below storm level.')
  assert.match(copy.liveStory(latest, 'GOES-18', new Date('2026-12-24T12:51Z'), 30), /live data is late.*31 min ago.*not known/)
})

test('Starcloud-1 near 56° is "at the edge", never "never"', () => {
  const near = copy.total({ ...quiet, highest: 55.95 }, 56, false)
  assert.equal(near, 'This storm: at the edge of the zone, within 0.1°.')
  assert.equal(copy.total({ ...quiet, highest: 55.95 }, 60, false), 'This storm: not exposed.')
  assert.equal(copy.nextChange({ open: false, change: 5000 }), '')
})

test('the ride says where Suncatcher M1 is and what the snow means', () => {
  assert.equal(copy.ride({ open: true, change: 8.2 }, true, true),
    'Suncatcher M1 is in the proton stream. Back in shelter in 8 min. White dots and lines: protons hitting a camera, illustrative.')
  assert.doesNotMatch(copy.ride({ open: true, change: 8 }, true, false), /White/)
  assert.equal(copy.ride({ open: false, change: 24 }, true, true),
    'Suncatcher M1 is inside the shelter. Next open-zone pass in 24 min. Earth’s magnetic field turns the protons away.')
  assert.equal(copy.ride({ open: true, change: 5 }, false, true), 'Suncatcher M1 is in the open zone, no storm. Back in shelter in 5 min.')
})

test('viewing angles are approximate and hidden flares are not seen', () => {
  assert.equal(copy.sighting(17.8), 'Sees this flare, about 18° off centre')
  assert.equal(copy.sighting(83.1), 'Sees this flare at the edge, about 83°')
  assert.equal(copy.sighting(142.3), 'Cannot see this flare')
})
