import * as T from 'three'
import type { Frame } from './camera.ts'

// Names are text in the page, so they stay sharp. Screen readers get the same facts from the panels.
// `beside` keeps a name off the globe and ties it to its place with a thin line. `id` tells which
// name this is when its text changes.
export type Mark = { id?: string, text: string, at: T.Vector3, dy?: number, beside?: boolean }
type Box = { x: number, y: number, w: number, h: number }
type Spot = { x: number, y: number, seen: boolean }

const GAP = 16 // px between the globe and a name
const EDGE = 8 // px to the border of the picture
const FADE = .16 // seconds
const PULL = 5 // how fast a name glides to a new place, 1 / seconds
const FAR = 1.3 // a longer way than this, in radians or steps of `dy`, is a fade and not a glide
const AROUND = [0, .2, -.2, .4, -.4, .65, -.65, .95, -.95, 1.3, -1.3, 1.7, -1.7, 2.2, -2.2]
const STEPS = [1, 1.3, 1.6, 2.2, -1, -2.2]

// One name on the screen. `now` and `goal` are its place: the direction from the middle of the globe
// for a name beside it, otherwise the distance from its spot in steps of `dy`.
type Label = {
  node: HTMLSpanElement, leader: HTMLElement
  mark: Mark | undefined, now: number, goal: number, speed: number, light: number
}

const meet = (a: Box, b: Box) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 + 6 && Math.abs(a.y - b.y) < (a.h + b.h) / 2 + 4
const between = (from: number, to: number) => Math.atan2(Math.sin(to - from), Math.cos(to - from)) // the shorter way round

export function createLabels(host: HTMLElement) {
  const labels = new Map<string, Label>()
  const screen = new T.Vector3(), ray = new T.Vector3()

  // The globe at the origin hides what lies behind it. `size` is its squared radius.
  function hidden(at: T.Vector3, camera: T.Vector3, size = .98) {
    ray.copy(at).sub(camera)
    const distance = ray.length(), along = -camera.dot(ray.normalize())
    return along > 0 && along < distance && camera.lengthSq() - along * along < size
  }
  function labelOf(id: string) {
    let label = labels.get(id)
    if (!label) {
      const node = host.appendChild(document.createElement('span')), leader = host.appendChild(document.createElement('i'))
      labels.set(id, label = { node, leader, mark: undefined, now: 0, goal: 0, speed: 0, light: 0 })
    }
    return label
  }
  function shine({ node, leader, mark, light }: Label) {
    node.style.opacity = light.toFixed(2)
    leader.style.opacity = mark?.beside ? light.toFixed(2) : '0'
  }
  // A spring without overshoot. It starts and stops softly at any frame rate.
  function glide(label: Label, seconds: number) {
    const away = label.now - label.goal, push = label.speed + PULL * away, fade = Math.exp(-PULL * seconds)
    label.now = label.goal + (away + push * seconds) * fade
    label.speed = (label.speed - PULL * push * seconds) * fade
    if (Math.abs(label.now - label.goal) < .001 && Math.abs(label.speed) < .001) { label.now = label.goal; label.speed = 0 }
  }

  return {
    hidden,
    // Earlier marks win when two would overlap. A name keeps its place for as long as the place is
    // good, then glides to a better one. When its text changes, or the way is long or blocked, it fades out and
    // comes back. `snap` puts everything in place at once. True while a name is still on its way.
    show(marks: Mark[], lens: T.PerspectiveCamera, { width, height, left, bottom }: Frame, globe: boolean, seconds: number, snap: boolean) {
      const project = (at: T.Vector3): Spot => {
        screen.copy(at).project(lens)
        return { x: (screen.x + 1) / 2 * width, y: (1 - screen.y) / 2 * height, seen: Math.abs(screen.x) < 1 && Math.abs(screen.y) < 1 && screen.z < 1 }
      }
      const middle = project(new T.Vector3())
      const reach = height / 2 / Math.tan(T.MathUtils.degToRad(lens.fov) / 2) / Math.sqrt(Math.max(.01, lens.position.lengthSq() - 1))
      const taken: Box[] = [], ids = marks.map(({ id, text }) => id ?? text)
      let moving = false

      function boxAt({ node, mark }: Label, spot: Spot, value: number): Box {
        const w = node.offsetWidth, h = node.offsetHeight
        if (!mark!.beside) return { x: T.MathUtils.clamp(spot.x, left + w / 2 + EDGE, width - w / 2 - EDGE), y: spot.y + value * (mark!.dy ?? 0), w, h }
        const dx = Math.cos(value), dy = Math.sin(value)
        return { x: middle.x + dx * (reach + GAP + w / 2), y: middle.y + dy * (reach + GAP + h / 2), w, h }
      }
      function good(label: Label, spot: Spot, value: number, others: Box[], slack = 1) {
        const box = boxAt(label, spot, value), { x, y, w, h } = box
        if (x - w / 2 < left + EDGE || x + w / 2 > width - EDGE || y - h / 2 < EDGE || y + h / 2 > height - bottom - EDGE / 2) return false
        if (others.some(other => meet(box, other))) return false
        if (!label.mark!.beside) return true
        const dx = Math.max(0, Math.abs(x - middle.x) - w / 2), dy = Math.max(0, Math.abs(y - middle.y) - h / 2)
        // No line across the whole globe: a name too far from its place is left out.
        return Math.hypot(dx, dy) > reach + 4 && Math.hypot(x - spot.x, y - spot.y) < reach * .9 * slack + w / 2
      }
      // Where a name is and all it still has to pass on its way.
      const wayOf = (label: Label, spot: Spot, goal = label.goal) => label.now === goal ? [boxAt(label, spot, goal)]
        : [0, .2, .4, .6, .8, 1].map(share => boxAt(label, spot, label.now + (goal - label.now) * share))
      const clash = (some: Box[], others: Box[]) => some.some(box => others.some(other => meet(box, other)))
      function best(label: Label, spot: Spot, others: Box[]) {
        if (!label.mark!.beside) return STEPS.find(value => good(label, spot, value, others))
        // Near its place, but rather at the sides than above the pole, where the paths cross.
        const cost = (value: number) => {
          const { x, y } = boxAt(label, spot, value)
          return Math.hypot(x - spot.x, y - spot.y) + Math.max(0, reach * .75 - Math.abs(x - middle.x))
        }
        const direction = Math.atan2(spot.y - middle.y, spot.x - middle.x)
        return AROUND.map(turn => direction + turn).filter(value => good(label, spot, value, others)).sort((a, b) => cost(a) - cost(b))[0]
      }

      marks.forEach((mark, i) => {
        const label = labelOf(ids[i]!), { node, leader } = label
        // The old text goes first, at its old spot.
        const changing = !snap && label.light > 0 && label.mark !== undefined && label.mark.text !== mark.text
        if (!changing) {
          label.mark = { ...mark, at: mark.at.clone() }
          if (node.textContent !== mark.text) node.textContent = mark.text
        }
        const spot = project(label.mark!.at)
        let wanted = !changing && spot.seen && !(globe && hidden(mark.at, lens.position, .94))
        if (wanted && label.light && !snap && label.now !== label.goal && clash(wayOf(label, spot), taken)) wanted = false
        else if (wanted && (snap || !label.light || !good(label, spot, label.goal, taken, 1.15))) {
          // Rather not where a later name already stands.
          const later = ids.slice(i + 1).flatMap((id, k) => {
            const other = labels.get(id)
            return other?.light && other.mark ? wayOf(other, project(marks[i + 1 + k]!.at)) : []
          })
          const next = best(label, spot, [...taken, ...later]) ?? best(label, spot, taken)
          if (next === undefined) wanted = false
          else if (snap || !label.light) { label.now = label.goal = next; label.speed = 0 }
          else {
            const way = mark.beside ? between(label.now, next) : next - label.now
            // Never through another name.
            if (Math.abs(way) > FAR || clash(wayOf(label, spot, label.now + way), [...taken, ...later])) wanted = false
            else label.goal = label.now + way
          }
        }
        const target = wanted ? 1 : 0
        label.light = snap ? target : T.MathUtils.clamp(label.light + (wanted ? 1 : -1) * seconds / FADE, 0, 1)
        if (snap) { label.now = label.goal; label.speed = 0 } else glide(label, seconds)
        if (label.light !== target || changing || (label.light && label.now !== label.goal)) moving = true
        shine(label)
        if (wanted) taken.push(...wayOf(label, spot))
        if (!label.light) return
        const place = boxAt(label, spot, label.now)
        node.style.transform = `translate(${(place.x - place.w / 2).toFixed(1)}px,${(place.y - place.h / 2).toFixed(1)}px)`
        if (!label.mark!.beside) return
        // From the place to the nearest side of the name.
        const x = T.MathUtils.clamp(spot.x, place.x - place.w / 2 - 4, place.x + place.w / 2 + 4), y = T.MathUtils.clamp(spot.y, place.y - place.h / 2, place.y + place.h / 2)
        leader.style.width = `${Math.hypot(x - spot.x, y - spot.y).toFixed(1)}px`
        leader.style.transform = `translate(${spot.x.toFixed(1)}px,${spot.y.toFixed(1)}px) rotate(${Math.atan2(y - spot.y, x - spot.x).toFixed(4)}rad)`
      })
      // Names of another view fade where they are.
      for (const [id, label] of labels) if (label.light && !ids.includes(id)) {
        label.light = snap ? 0 : Math.max(0, label.light - seconds / FADE)
        if (label.light) moving = true
        shine(label)
      }
      return moving
    },
    clear() { for (const { node, leader } of labels.values()) { node.remove(); leader.remove() } labels.clear() },
  }
}
