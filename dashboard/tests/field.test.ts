import test from 'node:test'
import assert from 'node:assert/strict'
import { DEGREE, EARTH_RADIUS_KM, geomagneticPole, invariantLatitude, toLatLon } from '../src/physics/field.ts'
import { near } from './files.ts'

test('the geomagnetic pole follows IGRF-14', () => {
  const now = toLatLon(geomagneticPole(new Date('2026-12-24T00:00Z')))
  near(now.latitude, 80.8, .1, 'latitude')
  near(now.longitude, -72.8, .1, 'longitude')
  const epoch = toLatLon(geomagneticPole(new Date('2025-01-01T00:00Z')))
  near(epoch.latitude, 80.79, .005, 'latitude in 2025.0')
  near(epoch.longitude, -72.76, .005, 'longitude in 2025.0')
})

test('invariant latitude on a dipole', () => {
  const pole = { x: 0, y: 0, z: 1 }
  const at = (radii: number, latitude: number) => invariantLatitude({
    x: radii * EARTH_RADIUS_KM * Math.cos(latitude * DEGREE), y: 0, z: radii * EARTH_RADIUS_KM * Math.sin(latitude * DEGREE),
  }, pole)
  near(at(1, 60), 60, 1e-9, 'on the ground it equals the magnetic latitude')
  near(at(1, -60), 60, 1e-9, 'and has no sign')
  near(at(4, 0), 60, 1e-9, 'L = 4 meets the ground at 60°')
  near(at(1.08, 90), 90, 1e-6, 'above the pole')
  assert.ok(at(1.08, 58) > 58, 'field lines come down at a higher latitude')
})

test('geostationary orbit lies outside the shelter in every scenario', () => {
  near(invariantLatitude({ x: 42164, y: 0, z: 0 }, { x: 0, y: 0, z: 1 }), 67.1, .1, 'GOES')
})
