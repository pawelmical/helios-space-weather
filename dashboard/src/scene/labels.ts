import * as T from 'three'
import type { Frame } from './camera.ts'

// Names are text in the page, so they stay sharp. Screen readers get the same facts from the panels.
// `beside` keeps a name off the globe and ties it to its place with a thin line.
export type Mark = { text: string, at: T.Vector3, dy?: number, beside?: boolean }
type Box = { x: number, y: number, w: number, h: number }

const GAP = 16 // px between the globe and a name
const EDGE = 8 // px to the border of the picture

export function createLabels(host: HTMLElement) {
  const names: HTMLSpanElement[] = [], leaders: HTMLElement[] = []
  const screen = new T.Vector3(), ray = new T.Vector3()

  // The globe at the origin hides what lies behind it.
  function hidden(at: T.Vector3, camera: T.Vector3) {
    ray.copy(at).sub(camera)
    const distance = ray.length(), along = -camera.dot(ray.normalize())
    return along > 0 && along < distance && camera.lengthSq() - along * along < .98
  }
  const meet = (a: Box, b: Box) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 + 6 && Math.abs(a.y - b.y) < (a.h + b.h) / 2 + 4

  return {
    hidden,
    // Earlier marks win when two would overlap.
    show(marks: Mark[], lens: T.PerspectiveCamera, { width, height, left, bottom }: Frame, globe: boolean) {
      const project = (at: T.Vector3) => {
        screen.copy(at).project(lens)
        return { x: (screen.x + 1) / 2 * width, y: (1 - screen.y) / 2 * height, seen: Math.abs(screen.x) < 1 && Math.abs(screen.y) < 1 && screen.z < 1 }
      }
      const taken: Box[] = [], middle = project(new T.Vector3())
      const reach = height / 2 / Math.tan(T.MathUtils.degToRad(lens.fov) / 2) / Math.sqrt(Math.max(.01, lens.position.lengthSq() - 1))
      marks.forEach(({ text, at, dy = 0, beside }, i) => {
        const node = names[i] ??= host.appendChild(document.createElement('span'))
        const leader = leaders[i] ??= host.appendChild(document.createElement('i'))
        if (node.textContent !== text) node.textContent = text
        const spot = project(at), w = node.offsetWidth, h = node.offsetHeight
        const inside = (box: Box) => box.x - w / 2 >= left + EDGE && box.x + w / 2 <= width - EDGE && box.y - h / 2 >= EDGE && box.y + h / 2 <= height - bottom - EDGE / 2
        let places: Box[]
        if (beside) {
          // Near its place, but rather at the sides than above the pole, where the paths cross.
          const cost = ({ x, y }: Box) => Math.hypot(x - spot.x, y - spot.y) + Math.max(0, reach * .75 - Math.abs(x - middle.x))
          // Around the globe, starting from the direction of the place itself.
          const angle = Math.atan2(spot.y - middle.y, spot.x - middle.x)
          places = [0, .2, -.2, .4, -.4, .65, -.65, .95, -.95, 1.3, -1.3, 1.7, -1.7, 2.2, -2.2].map(turn => {
            const dx = Math.cos(angle + turn), dy = Math.sin(angle + turn)
            return { x: middle.x + dx * (reach + GAP) + dx * w / 2, y: middle.y + dy * (reach + GAP) + dy * h / 2, w, h }
          }).filter(({ x, y }) => {
            const dx = Math.max(0, Math.abs(x - middle.x) - w / 2), dy = Math.max(0, Math.abs(y - middle.y) - h / 2)
            return Math.hypot(dx, dy) > reach + 4
          // No line across the whole globe: a name too far from its place is left out.
        }).filter(({ x, y }) => Math.hypot(x - spot.x, y - spot.y) < reach * .9 + w / 2).sort((a, b) => cost(a) - cost(b))
        } else {
          const x = T.MathUtils.clamp(spot.x, left + w / 2 + EDGE, width - w / 2 - EDGE)
          places = [1, 1.3, 1.6, 2.2, -1, -2.2].map(step => ({ x, y: spot.y + step * dy, w, h }))
        }
        const place = spot.seen && !(globe && hidden(at, lens.position)) ? places.find(box => inside(box) && !taken.some(other => meet(box, other))) : undefined
        node.style.opacity = place ? '1' : '0'
        leader.style.opacity = place && beside ? '1' : '0'
        if (!place) return
        taken.push(place)
        node.style.transform = `translate(${(place.x - w / 2).toFixed(1)}px,${(place.y - h / 2).toFixed(1)}px)`
        if (!beside) return
        // From the place to the nearest side of the name.
        const x = T.MathUtils.clamp(spot.x, place.x - w / 2 - 4, place.x + w / 2 + 4), y = T.MathUtils.clamp(spot.y, place.y - h / 2, place.y + h / 2)
        leader.style.width = `${Math.hypot(x - spot.x, y - spot.y).toFixed(1)}px`
        leader.style.transform = `translate(${spot.x.toFixed(1)}px,${spot.y.toFixed(1)}px) rotate(${Math.atan2(y - spot.y, x - spot.x).toFixed(4)}rad)`
      })
      for (const node of [...names.slice(marks.length), ...leaders.slice(marks.length)]) node.style.opacity = '0'
    },
    clear() { for (const node of [...names, ...leaders]) node.remove(); names.length = leaders.length = 0 },
  }
}
