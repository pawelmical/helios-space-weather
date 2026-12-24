import type { ObserverId } from '../physics/observers.ts'
import { el } from './dom.ts'

// The text blocks beside the 3D view. main.ts fills in the lines that change.
function block(host: HTMLElement, name: string, detail: string, facts: string[]) {
  const state = el('p', { class: 'now' }), more = facts.map(text => el('p', {}, text)), title = el('h2', {}, name, el('span', {}, detail))
  host.append(el('section', {}, title, state, ...more))
  return { title, state, more }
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
// The name of an observer is a button. It lights the side of the Sun that this observer sees:
// for as long as the pointer rests on it, or until it is pressed again.
export function observerPanels(host: HTMLElement, choose: (id: ObserverId | null) => void) {
  let pressed: ObserverId | null = null
  const panels = (['l1', 'l4', 'l5'] as const).map(id => {
    const [name, detail, fact] = OBSERVER_TEXT[id]
    const { title, state, more } = block(host, name, detail, [fact])
    more[0]!.className = 'more'
    const button = el('button', { type: 'button', 'aria-pressed': 'false', 'data-observer': id })
    button.append(...title.childNodes)
    title.replaceChildren(button)
    button.addEventListener('pointerenter', event => { if (event.pointerType === 'mouse') choose(id) })
    button.addEventListener('pointerleave', () => choose(pressed))
    button.addEventListener('click', () => {
      pressed = pressed === id ? null : id
      for (const other of panels) other.button.setAttribute('aria-pressed', String(other.id === pressed))
      choose(pressed)
    })
    return { id, button, state }
  })
  return panels.map(({ state }) => state)
}
