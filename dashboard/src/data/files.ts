import type { Storm } from '../physics/flux.ts'
import type { Elements } from '../physics/orbit.ts'

export type Snapshot = { source: string, retrieved: string, elements: Elements[] }

const DATA = import.meta.env.BASE_URL + 'data/'
const STORMS = ['2003', '2000', '2017']

async function read<T>(name: string): Promise<T> {
  const response = await fetch(`${DATA}${name}.json`)
  if (!response.ok) throw new Error(`${name}.json: HTTP ${response.status}`)
  return response.json()
}

export const readStorms = () => Promise.all(STORMS.map(id => read<Storm>(`storm-${id}`)))
export const readSnapshot = () => read<Snapshot>('elements')
