import type { ObserverId } from '../physics/observers.ts'
import { el } from './dom.ts'

// The text blocks beside the 3D view. main.ts fills in the lines that change.
function block(host: HTMLElement, name: string, detail: string, facts: string[]) {
  const state = el('p', { class: 'now' }), more = facts.map(text => el('p', {}, text))
  host.append(el('section', {}, el('h2', {}, name, el('span', {}, detail)), state, ...more))
  return { state, more }
}

// `tilts` are the inclinations from the orbital elements, in degrees.
export function satellitePanels(host: HTMLElement, tilts: number[], estimate: string) {
  return [['Suncatcher M1', 'Google'], ['Starcloud-1', 'Starcloud']].map(([name, owner], i) => {
    const { state, more } = block(host, name!, `${owner}, orbit tilted ${tilts[i]!.toFixed(1)}°`, ['', '', estimate])
    more[2]!.className = 'fine'
    return { state, next: more[0]!, total: more[1]!, estimate: more[2]! }
  })
}

const OBSERVER_TEXT: Record<ObserverId, [string, string, string]> = {
  l1: ['HELIOS L1', 'On the line to the Sun', 'Measures protons where they pass, at almost the same time as they reach Earth. Fast electrons can arrive 30 to 90 minutes before them.'],
  l4: ['HELIOS L4', '60° ahead of Earth', 'Faces the side whose magnetic path leads to Earth.'],
  l5: ['HELIOS L5', '60° behind Earth', 'Sees active regions days before they face Earth.'],
}
export const observerPanels = (host: HTMLElement) =>
  (['l1', 'l4', 'l5'] as const).map(id => {
    const [name, detail, fact] = OBSERVER_TEXT[id]
    return block(host, name, detail, [fact]).state
  })
