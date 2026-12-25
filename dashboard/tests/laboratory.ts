// Looks at the page from outside, so the built page needs no code for tests.
export type Spot = [number, number]
export type Picture = { light: number, saving: string, eye: number[] }
export type Laboratory = {
  pictures: Picture[] // everything drawn so far
  broken: number // shaders with broken pixels
  spots(): Spot[] // the middle and the north pole of the globe in the picture, in CSS px
  eye(): number[] // where the camera is, in the axes of the scene
  hold(): void // from now on time passes only in step()
  step(ms: number): boolean // draws one frame. True when the page asks for another one
  painted(): Promise<void> // the browser has painted, so a new layout has reached the page
}
declare global { interface Window { lab: Laboratory } }

// GLSL for one bad pixel in every block of 64 by 64. The last one makes a product larger than 1, as rounding can.
export const BROKEN = {
  'NaN': ['gl_FragColor = vec4(color, 1.);', '$& if (BAD) gl_FragColor.rgb = vec3(uintBitsToFloat(0x7fc00000u));'],
  '+Inf': ['gl_FragColor = vec4(color, 1.);', '$& if (BAD) gl_FragColor.rgb = vec3(uintBitsToFloat(0x7f800000u));'],
  '-Inf': ['gl_FragColor = vec4(color, 1.);', '$& if (BAD) gl_FragColor.rgb = vec3(uintBitsToFloat(0xff800000u));'],
  'rounding': ['max(dot(n, view), 0.)', '($& + (BAD ? 2. : 0.))'],
} as const

// Runs in the page before its own scripts.
export function laboratory(broken: readonly [string, string] | null) {
  const gl = WebGL2RenderingContext.prototype, names = new WeakMap<WebGLUniformLocation, string>(), camera: Record<string, number[]> = {}
  const { getUniformLocation, uniformMatrix4fv, bindFramebuffer, drawArrays, shaderSource } = gl
  const small = document.createElement('canvas'), pen = small.getContext('2d', { willReadFrequently: true })!
  const native = window.requestAnimationFrame.bind(window), Observer = window.ResizeObserver
  let drawn: HTMLCanvasElement | undefined, onScreen = true, held = false, time = 0, waiting: FrameRequestCallback[] = []
  small.width = 64
  small.height = 36

  const lab: Laboratory = window.lab = {
    pictures: [], broken: 0,
    spots() {
      const { clientWidth, clientHeight } = document.querySelector('#scene')!
      const times = (m: number[], v: number[]) => [0, 1, 2, 3].map(row => v.reduce((sum, value, k) => sum + m[k * 4 + row]! * value, 0))
      return [[0, 0, 0, 1], [0, 1, 0, 1]].map(spot => {
        const [x, y, , w] = times(camera.projectionMatrix!, times(camera.viewMatrix!, spot)) as [number, number, number, number]
        return [(x / w + 1) / 2 * clientWidth, (1 - y / w) / 2 * clientHeight]
      })
    },
    // The view matrix turns and shifts. Undo the turn to get the place.
    eye() { const m = camera.viewMatrix!; return [0, 1, 2].map(k => -(m[k * 4]! * m[12]! + m[k * 4 + 1]! * m[13]! + m[k * 4 + 2]! * m[14]!)) },
    hold() { held = true; time = performance.now() },
    step(ms) {
      const now = waiting
      waiting = []
      time += ms
      for (const run of now) { run(time); look() }
      return waiting.length > 0
    },
    painted: () => new Promise(done => native(() => native(() => native(() => done())))),
  }
  // Has to run in the same task as the drawing. Later the canvas may be empty.
  function look() {
    if (!drawn) return
    pen.drawImage(drawn, 0, 0, 64, 36)
    const { data } = pen.getImageData(0, 0, 64, 36)
    let sum = 0
    for (let i = 0; i < data.length; i += 4) sum += data[i]! * .3 + data[i + 1]! * .6 + data[i + 2]! * .1
    lab.pictures.push({ light: sum / (64 * 36), saving: drawn.dataset.saving ?? '', eye: lab.eye() })
    drawn = undefined
  }
  window.requestAnimationFrame = run => held ? waiting.push(run) : native(now => { run(now); look() })
  window.ResizeObserver = class extends Observer {
    constructor(run: ResizeObserverCallback) { super((...news) => { run(...news); look() }) }
  }

  gl.getUniformLocation = function (program, name) {
    const place = getUniformLocation.call(this, program, name)
    if (place) names.set(place, name)
    return place
  }
  gl.uniformMatrix4fv = function (this: WebGL2RenderingContext, place: WebGLUniformLocation | null, ...rest: [GLboolean, Float32List]) {
    const name = place && names.get(place), matrix = rest[1]
    // The glow and the snow use a flat projection. Only the camera of the scene counts.
    if (name === 'viewMatrix' || (name === 'projectionMatrix' && matrix[11] === -1)) camera[name] = Array.from(matrix)
    uniformMatrix4fv.call(this, place, ...rest)
  }
  gl.bindFramebuffer = function (target, buffer) {
    if (target !== this.READ_FRAMEBUFFER) onScreen = !buffer
    bindFramebuffer.call(this, target, buffer)
  }
  // The last step of every picture is one triangle without an index.
  gl.drawArrays = function (...values) {
    if (onScreen && this.canvas instanceof HTMLCanvasElement) drawn = this.canvas
    drawArrays.apply(this, values)
  }
  gl.shaderSource = function (shader, source) {
    // Only the ground of the globe has this uniform.
    if (broken && /uniform float uShoulder/.test(source) && source.includes(broken[0])) {
      lab.broken++
      source = source.replace(broken[0], broken[1].replace('BAD', 'all(lessThan(mod(gl_FragCoord.xy, 64.), vec2(1.)))'))
    }
    shaderSource.call(this, shader, source)
  }
}
