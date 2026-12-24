import * as T from 'three'

// Names are text in the page, so they stay sharp. Screen readers get the same facts from the panels.
export type Mark = { text: string, at: T.Vector3, dy: number }

export function createLabels(host: HTMLElement) {
  const nodes: HTMLSpanElement[] = [], screen = new T.Vector3(), ray = new T.Vector3()

  // The globe at the origin hides what lies behind it.
  function hidden(at: T.Vector3, camera: T.Vector3) {
    ray.copy(at).sub(camera)
    const distance = ray.length(), along = -camera.dot(ray.normalize())
    return along > 0 && along < distance && camera.lengthSq() - along * along < .98
  }

  return {
    // Earlier marks win when two would overlap.
    show(marks: Mark[], lens: T.PerspectiveCamera, width: number, height: number, globe: boolean) {
      const taken: { x: number, y: number, half: number }[] = []
      marks.forEach(({ text, at, dy }, i) => {
        const node = nodes[i] ?? host.appendChild(document.createElement('span'))
        nodes[i] = node
        if (node.textContent !== text) node.textContent = text
        screen.copy(at).project(lens)
        const half = node.offsetWidth / 2
        const x = T.MathUtils.clamp((screen.x + 1) / 2 * width, half + 8, width - half - 8), y = (1 - screen.y) / 2 * height
        const free = (line: number) => taken.every(other => Math.abs(other.y - line) > 18 || Math.abs(other.x - x) > other.half + half + 6)
        const line = [y + dy, y + 2.2 * dy, y - dy, y - 2.2 * dy].find(free)
        const inside = Math.abs(screen.x) < 1 && Math.abs(screen.y) < 1 && screen.z < 1
        const visible = line !== undefined && inside && line > 10 && line < height - 10 && !(globe && hidden(at, lens.position))
        node.style.opacity = visible ? '1' : '0'
        if (!visible) return
        taken.push({ x, y: line, half })
        node.style.transform = `translate(${x.toFixed(1)}px,${line.toFixed(1)}px) translate(-50%,-50%)`
      })
      for (const node of nodes.slice(marks.length)) node.style.opacity = '0'
    },
    clear() { for (const node of nodes) node.remove(); nodes.length = 0 },
  }
}
