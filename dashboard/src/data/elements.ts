import { createOrbit, type Elements } from '../physics/orbit.ts'
import type { Snapshot } from './files.ts'

// CelesTrak updates its elements every two hours at most and asks clients not to ask more often.
const KEEP_MS = 2 * 3600e3
const RETRY_MS = 30 * 60e3 // wait after a failed request, also across page loads
const KEY = 'helios-elements'

type Stored = { asked: number, retrieved?: string, elements?: Elements[] }
export type CurrentElements = { retrieved: string, elements: Elements[], fresh: boolean }
type Store = Pick<Storage, 'getItem' | 'setItem'>

function recall(store: Store): Stored | null {
  try { return JSON.parse(store.getItem(KEY) ?? 'null') } catch { return null }
}
// Private windows can refuse storage. The page then asks again after a reload.
function remember(store: Store, value: Stored) {
  try { store.setItem(KEY, JSON.stringify(value)) } catch { /* works without */ }
}

async function ask(source: string, id: number): Promise<Elements> {
  const response = await fetch(source.replace('{id}', String(id)), { signal: AbortSignal.timeout(15e3) })
  if (!response.ok) throw new Error(`CelesTrak: HTTP ${response.status}`)
  const [entry] = await response.json() as Elements[]
  if (Number(entry?.NORAD_CAT_ID) !== id) throw new Error(`CelesTrak: no elements for ${id}`)
  createOrbit(entry!) // throws when the elements cannot be used
  return entry!
}

// Elements for "Live now" only. Past storms always use the snapshot, so their numbers stay the same.
// `fresh` is false when the page has to fall back to the snapshot, which it must then say.
export async function readCurrentElements(snapshot: Snapshot, store: Store, now = Date.now()): Promise<CurrentElements> {
  const stored = recall(store)
  const usable = (value: Stored | null): value is Required<Stored> => Boolean(value?.elements && value.retrieved)
  const age = usable(stored) ? now - Date.parse(stored.retrieved) : Infinity
  if (usable(stored) && age >= 0 && age < KEEP_MS) return { retrieved: stored.retrieved, elements: stored.elements, fresh: true }
  const saved = { retrieved: snapshot.retrieved, elements: snapshot.elements, fresh: false }
  if (stored && now - stored.asked < RETRY_MS) return saved
  try {
    const elements = await Promise.all(snapshot.elements.map(entry => ask(snapshot.source, Number(entry.NORAD_CAT_ID))))
    const retrieved = new Date(now).toISOString()
    remember(store, { asked: now, retrieved, elements })
    return { retrieved, elements, fresh: true }
  } catch (error) {
    console.warn('Current orbits are unavailable, using the saved ones.', error)
    remember(store, { asked: now })
    return saved
  }
}
