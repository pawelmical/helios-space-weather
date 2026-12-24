// Earth's magnetic field as a tilted dipole through the centre of the Earth.
export type Vector = { x: number, y: number, z: number }

export const DEGREE = Math.PI / 180
export const EARTH_RADIUS_KM = 6371.2 // reference radius of the IGRF

// Degree-1 terms of IGRF-14 for 2025.0 in nT and their change per year, stated for 2025-2030.
// https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt
const EPOCH = 2025
const G10 = [-29350.0, 12.6] as const
const G11 = [-1410.3, 10.0] as const
const H11 = [4545.5, -21.5] as const

const YEAR_MS = 365.25 * 86400e3

// Unit vector to the geomagnetic north pole, in Earth-fixed axes (z north, x at Greenwich).
export function geomagneticPole(date: Date): Vector {
  const years = (date.getTime() - Date.UTC(EPOCH, 0, 1)) / YEAR_MS
  const at = ([value, change]: readonly [number, number]) => value + change * years
  const x = -at(G11), y = -at(H11), z = -at(G10)
  const size = Math.hypot(x, y, z)
  return { x: x / size, y: y / size, z: z / size }
}

export function toLatLon({ x, y, z }: Vector) {
  return { latitude: Math.atan2(z, Math.hypot(x, y)) / DEGREE, longitude: Math.atan2(y, x) / DEGREE }
}

// Where the dipole field line through a point meets the ground, as a magnetic latitude in degrees.
// L = r / cos²(λm) and Λ = arccos(sqrt(1 / L)), with r in Earth radii. Position in km, Earth-fixed.
export function invariantLatitude(position: Vector, pole: Vector) {
  const r = Math.hypot(position.x, position.y, position.z)
  const sine = (position.x * pole.x + position.y * pole.y + position.z * pole.z) / r
  const inverseL = (1 - sine * sine) * EARTH_RADIUS_KM / r
  return Math.acos(Math.sqrt(Math.min(1, inverseL))) / DEGREE
}

// Three scenarios for the edge of the magnetic shelter, not measurements of the replayed storms.
// Range from POES data for 16 MeV protons, arXiv:1611.08171. Day side: 66.5° at Dst = 0 without
// northward Bz, never below 58°. Night side: never below 56°.
export const SHELTER_EDGES = [
  { edge: 66, name: 'Quiet field' },
  { edge: 60, name: 'Disturbed' },
  { edge: 56, name: 'Extreme' },
] as const
