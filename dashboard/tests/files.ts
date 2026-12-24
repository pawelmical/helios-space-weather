import { readFileSync } from 'node:fs'
import { createOrbit, type Elements } from '../src/physics/orbit.ts'
import type { Storm } from '../src/physics/flux.ts'

const read = (name: string) => JSON.parse(readFileSync(new URL(`../public/data/${name}.json`, import.meta.url), 'utf8'))

export const storms: Record<string, Storm> =
  Object.fromEntries(['2000', '2003', '2017'].map(id => [id, read(`storm-${id}`)]))
const snapshot: { retrieved: string, elements: Elements[] } = read('elements')
export const snapshotDate = new Date(snapshot.retrieved)
export const elements = Object.fromEntries(snapshot.elements.map(entry => [entry.NORAD_CAT_ID, entry]))
export const suncatcher = createOrbit(elements[100902]!)
export const starcloud = createOrbit(elements[66303]!)

export function near(actual: number, expected: number, tolerance: number, what: string) {
  if (!(Math.abs(actual - expected) <= tolerance)) {
    throw new Error(`${what}: ${actual} is not within ${tolerance} of ${expected}`)
  }
}
