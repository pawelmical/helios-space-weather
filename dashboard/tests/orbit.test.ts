import test from 'node:test'
import assert from 'node:assert/strict'
import { DEGREE, geomagneticPole, toLatLon } from '../src/physics/field.ts'
import { latitudeTrack, measureExposure } from '../src/physics/exposure.ts'
import { createOrbit, replayStart, sunDirection, type Orbit } from '../src/physics/orbit.ts'
import { elements, near, snapshotDate, starcloud, suncatcher } from './files.ts'

test('satellite.js reads a six-digit catalogue number', () => {
  assert.equal(elements[100902]!.NORAD_CAT_ID, 100902)
  assert.equal(suncatcher.id, 100902)
  assert.equal(suncatcher.name, 'PROJECT SUNCATCHER M1')
  assert.equal(starcloud.id, 66303)
})

test('unusable elements are an error', () => {
  assert.throws(() => createOrbit({ ...elements[66303]!, ECCENTRICITY: 1.5 }), /STARCLOUD-1/)
})

// Inertial positions in km from the Python package sgp4 2.27, an independent SGP4 implementation.
const reference: [Orbit, string, number, number, number][] = [
  [suncatcher, '2026-12-24', -1599.568, -5020.682, 4434.688],
  [suncatcher, '2026-12-25', -2814.921, -5876.981, -2257.643],
  [suncatcher, '2026-12-28', 2506.937, 6053.343, 2137.543],
  [suncatcher, '2027-01-03', 1865.058, 6329.792, 1987.089],
  [starcloud, '2026-12-24', 5573.101, 2833.986, -2871.03],
  [starcloud, '2026-12-25', -3486.381, 4336.085, -4041.605],
  [starcloud, '2026-12-28', 6414.141, 105.857, -2486.237],
  [starcloud, '2027-01-03', -5274.043, 3940.61, 1961.712],
]
test('positions agree with an independent SGP4', () => {
  for (const [orbit, day, x, y, z] of reference) {
    const date = new Date(day + 'T00:00Z'), found = orbit.position(date)
    const days = (date.getTime() - Date.UTC(2000, 0, 1, 12)) / 86400e3
    const turn = (280.46061837 + 360.98564736629 * days) % 360 * DEGREE // Greenwich sidereal angle
    near(found.x, x * Math.cos(turn) + y * Math.sin(turn), .1, `${orbit.name} ${day} x`)
    near(found.y, y * Math.cos(turn) - x * Math.sin(turn), .1, `${orbit.name} ${day} y`)
    near(found.z, z, .1, `${orbit.name} ${day} z`)
  }
})

test('altitude and inclination match the catalogue', () => {
  for (const [orbit, altitude, highest] of [[suncatcher, 513, 180 - 97.44], [starcloud, 497, 45.39]] as const) {
    const points = Array.from({ length: 1440 }, (_, i) => orbit.position(new Date(snapshotDate.getTime() + i * 60e3)))
    const mean = points.reduce((sum, p) => sum + Math.hypot(p.x, p.y, p.z), 0) / points.length - 6378.137
    near(mean, altitude, 5, orbit.name + ' altitude')
    near(Math.max(...points.map(p => toLatLon(p).latitude)), highest, .2, orbit.name + ' highest latitude')
  }
})

test('share of time beyond the shelter edge over ten days', () => {
  const step = 20, steps = 10 * 86400 / step
  const start = (id: number) => new Date(elements[id]!.EPOCH + 'Z')
  const sun = latitudeTrack(suncatcher, start(100902), steps, step)
  const star = latitudeTrack(starcloud, start(66303), steps, step)
  for (const [edge, percent] of [[66, 25.5], [60, 33.1], [56, 38.1]] as const) {
    const found = measureExposure(sun, step, edge)
    near(found.share * 100, percent, 1, `Suncatcher M1 at ${edge}°`)
    near(found.passes / 10, 30, 1, `Suncatcher M1 passes per day at ${edge}°`)
  }
  assert.equal(measureExposure(star, step, 66).passes, 0)
  assert.equal(measureExposure(star, step, 60).passes, 0)
  // Its orbit only grazes 56°, so the share depends on hundredths of a degree.
  assert.ok(measureExposure(star, step, 56).share < .005)
  near(Math.max(...star), 56, .2, 'highest invariant latitude of Starcloud-1')
})

test('a replay keeps the time of day of the storm', () => {
  const start = replayStart(new Date('2000-07-14T06:00Z'), new Date('2026-12-24T11:27Z'))
  assert.equal(start.toISOString(), '2026-12-24T06:00:00.000Z')
  assert.ok(geomagneticPole(start).z > 0)
})

test('the Sun stands where the almanac puts it', () => {
  const winter = sunDirection(new Date('2026-12-24T00:00Z')), spring = sunDirection(new Date('2026-03-20T14:46Z'))
  near(Math.asin(winter.z) / DEGREE, -23.42, .05, 'declination on 24 December')
  near(Math.asin(spring.z) / DEGREE, 0, .05, 'declination at the March equinox')
  near(Math.atan2(spring.y, spring.x) / DEGREE, 0, .05, 'right ascension at the March equinox')
})
