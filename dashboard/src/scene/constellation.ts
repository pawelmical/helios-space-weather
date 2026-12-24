import { OBSERVERS, type ObserverId } from '../physics/observers.ts'

// Drawing positions for the HELIOS concept. Earth is at longitude 0°.
export type Vec = readonly [number, number, number]

// At true scale L1 sits inside the enlarged Earth and the Sun is a pinprick.
// Angles are true. Radii and the L1 distance are drawn schematically.
export const DRAWN = { sun: .34, earth: .085, l1: .85 } as const

// North is +y. Longitude grows counterclockwise seen from the north, so L4 leads Earth.
export function place(longitude: number, au: number): Vec {
  const angle = longitude * Math.PI / 180
  return [au * Math.cos(angle), 0, -au * Math.sin(angle)]
}

export function drawnObserver(id: ObserverId): Vec {
  return place(OBSERVERS.find(observer => observer.id === id)!.west, id === 'l1' ? DRAWN.l1 : 1)
}
