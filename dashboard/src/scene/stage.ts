import type { Pose, Scene } from './scene.ts'

// Lifetime of the 3D view. Without WebGL, or when the context is lost, the page says so and
// everything else keeps working.
export function createStage(canvas: HTMLCanvasElement, host: HTMLElement, notice: HTMLElement, assets: string,
  clear: () => { left: number, bottom: number }, changed: () => void, opened: (scene: Scene) => void) {
  let scene: Scene | undefined, loading = false, generation = 0, visible = true
  const pose: Pose = { view: undefined, yaw: 0, pitch: 0 }

  function close(message: string) {
    generation++
    scene?.dispose()
    scene = undefined
    canvas.hidden = true
    notice.textContent = message
    notice.hidden = false
    changed()
  }
  async function open() {
    if (scene || loading) return
    loading = true
    const current = generation
    try {
      const context = canvas.getContext('webgl2', { antialias: false })
      if (!context || context.isContextLost()) {
        return close('The 3D view needs WebGL 2, which this browser does not offer. The timeline and all numbers work without it.')
      }
      canvas.hidden = false
      const { mountScene } = await import('./scene.ts')
      const next = await mountScene(canvas, context, host, assets, clear, changed, pose)
      if (current !== generation) return next.dispose()
      scene = next
      opened(next)
      notice.hidden = true
      changed()
    } catch (error) {
      console.warn('The 3D view is unavailable.', error)
      close('The 3D view could not start. The timeline and all numbers work without it.')
    } finally { loading = false }
  }
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault()
    close('The browser stopped the 3D view. It comes back when graphics memory is free. The timeline still works.')
  })
  canvas.addEventListener('webglcontextrestored', () => { canvas.hidden = false; void open() })
  // On a phone the view can scroll out of sight. It then rests.
  new IntersectionObserver(([entry]) => {
    visible = entry!.isIntersecting
    changed()
  }).observe(canvas.parentElement!)
  void open()
  return { get scene() { return visible ? scene : undefined } }
}
