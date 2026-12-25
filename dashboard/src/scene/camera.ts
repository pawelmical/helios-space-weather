import * as T from 'three'

export type View = 'earth' | 'ride' | 'goes' | 'helios'
export type Turn = { yaw: number, pitch: number }
// The part of the picture that no text covers, in CSS px, and the size of the whole picture.
export type Frame = { width: number, height: number, left: number, bottom: number }
type Goal = { position: T.Vector3, target: T.Vector3, up: T.Vector3, fov: number }

const { clamp, damp, degToRad, lerp, radToDeg, smootherstep } = T.MathUtils
const UP = new T.Vector3(0, 1, 0)
const OPENING = 4.6 // seconds

// Resting places as angles around the target. `wide` and `tall` are half the size of what has to
// fit into the free part of the picture, in units of the scene.
const REST = {
  earth: { azimuth: 1.36, elevation: .56, wide: 1.36, tall: 1.25, fov: 30, target: [0, .06, 0] },
  goes: { azimuth: -.62, elevation: .34, wide: 7.5, tall: 3.5, fov: 30, target: [0, 0, 0] },
  helios: { azimuth: -.70, elevation: .52, wide: 1.02, tall: .66, fov: 30, target: [.36, -.03, 0] },
} as const

// How far to stand so that a thing of the given half size fits into the free part.
function distance(wide: number, tall: number, fov: number, { width, height, left, bottom }: Frame) {
  const scale = height / 2 / Math.tan(degToRad(fov) / 2) // px at distance 1
  return Math.hypot(1, scale * Math.max(wide / ((width - left) / 2), tall / ((height - bottom) / 2)))
}

function resting(view: keyof typeof REST, turn: Turn, frame: Frame, sun: T.Vector3, opening: number): Goal {
  const { azimuth, elevation, wide, tall, fov, target } = REST[view], upright = frame.width < frame.height * 1.2
  // Near Earth the camera keeps its place relative to the Sun, so the edge of the night stays in
  // view. On an upright screen GOES has to stand closer to the middle.
  const base = view === 'helios' ? azimuth : (view === 'goes' && upright ? -.18 : azimuth) + Math.atan2(sun.z, sun.x)
  const centre = new T.Vector3(...target), far = distance(wide, tall, fov, frame) * lerp(1, .8, opening)
  // The opening starts in Earth's shadow, with the Sun just clear of the globe at its upper right.
  const height = Math.asin(sun.y), clearance = Math.asin(Math.min(1, 1 / far)) + .012
  const around = lerp(base, Math.atan2(sun.z, sun.x) + Math.PI - clearance * .8 / Math.cos(height), opening) + turn.yaw
  const above = clamp(lerp(elevation, clearance * .6 - height, opening) + turn.pitch, view === 'helios' ? .08 : -1.3, 1.45)
  return {
    position: new T.Vector3(Math.cos(above) * Math.cos(around), Math.sin(above), Math.cos(above) * Math.sin(around))
      .multiplyScalar(far).add(centre),
    target: centre, up: UP, fov,
  }
}

type Ride = { behind: T.Vector3, ahead: T.Vector3, here: T.Vector3 }

// Just behind and above the satellite, looking along its path to the horizon. Beside a column of
// text the camera leans, so that the ground falls away towards the lower right and the text keeps
// a black sky behind it.
function riding({ behind, ahead, here }: Ride, turn: Turn, lean: number): Goal {
  const up = here.clone().normalize(), target = ahead.clone().setLength(1.02)
  const side = new T.Vector3().crossVectors(up, target).normalize()
  target.applyAxisAngle(up, turn.yaw * .6).addScaledVector(up, turn.pitch * .4)
  const position = behind.clone().setLength(behind.length() + .075).addScaledVector(side, .06)
  return { position, target, up: up.applyAxisAngle(target.clone().sub(position).normalize(), lean), fov: 50 }
}

export function createCamera() {
  const lens = new T.PerspectiveCamera(32, 1, .01, 160)
  const now: Goal = { position: new T.Vector3(), target: new T.Vector3(), up: UP.clone(), fov: 32 }
  const centre = { x: 0, y: 0 }
  const room: Frame = { width: 0, height: 0, left: 0, bottom: 0 } // the frame the camera has settled on so far
  // What was left of the way when the camera caught up with the satellite. It fades, so there is no jerk.
  const rest = { position: new T.Vector3(), target: new T.Vector3() }
  let current: View | undefined, arrived = false, clock = 0
  const turnBetween = new T.Quaternion(), still = new T.Quaternion()

  return {
    lens,
    open() { clock = OPENING },
    // The camera goes on from where it is, so leaving the opening is not a jump.
    skip() { clock = 0 },
    // True while the camera is still travelling.
    move(view: View, turn: Turn, ride: Ride, sun: T.Vector3, frame: Frame, elapsed: number, cut: boolean) {
      if (view !== 'earth') clock = 0
      clock = Math.max(0, clock - elapsed)
      const opening = smootherstep(clock / OPENING, 0, 1), beside = frame.left > 0
      // A new size does not move the globe at once: the camera eases from the old frame to the new one.
      const settle = cut || !room.width ? 1 : 1 - Math.exp(-3.4 * elapsed)
      let settled = true
      for (const key of ['width', 'height', 'left', 'bottom'] as const) {
        room[key] += (frame[key] - room[key]) * settle
        if (Math.abs(frame[key] - room[key]) < .05) room[key] = frame[key]
        else settled = false
      }
      const goal = view === 'ride' ? riding(ride, turn, beside ? .66 : .1) : resting(view, turn, room, sun, opening)
      // The concept is another scene, so there is no path to it.
      const jump = cut || !current || (view === 'helios') !== (current === 'helios')
      if (view !== current) arrived = false
      current = view
      const locked = view === 'ride' && arrived
      const share = jump || locked || opening ? 1 : 1 - Math.exp(-3.4 * elapsed)
      const keep = jump ? 0 : Math.exp(-3.4 * elapsed)
      const from = now.position.length(), to = goal.position.length()
      if (share === 1) now.position.copy(goal.position)
      else {
        // Travel around the globe, never through it.
        turnBetween.setFromUnitVectors(now.position.clone().normalize(), goal.position.clone().normalize())
        now.position.applyQuaternion(still.identity().slerp(turnBetween, share)).setLength(damp(from, to, 3.4, elapsed))
      }
      now.target.lerp(goal.target, share)
      now.up.lerp(goal.up, share).normalize()
      now.fov += (goal.fov - now.fov) * share
      if (locked) for (const key of ['position', 'target'] as const) {
        rest[key].multiplyScalar(keep)
        if (rest[key].length() < 1e-5) rest[key].set(0, 0, 0)
        now[key].add(rest[key])
      }
      const near = now.position.distanceTo(goal.position) < (view === 'ride' ? .02 : .002) && now.target.distanceTo(goal.target) < .01
      if (near && !arrived) {
        arrived = true
        for (const key of ['position', 'target'] as const) rest[key].subVectors(now[key], goal[key])
      }
      lens.up.copy(now.up)
      lens.position.copy(now.position)
      // The picture is laid out for `room` and kept at the top left of the canvas, px for px.
      const wide = room.width / frame.width, tall = room.height / frame.height
      lens.fov = 2 * radToDeg(Math.atan(Math.tan(degToRad(now.fov) / 2) / tall))
      lens.aspect = frame.width / frame.height
      lens.lookAt(now.target)
      lens.updateProjectionMatrix()
      // Move the middle of the picture to the middle of its free part.
      const x = room.left / room.width, y = room.bottom / room.height
      if (jump) Object.assign(centre, { x, y })
      else for (const [axis, value] of [['x', x], ['y', y]] as const) centre[axis] += (value - centre[axis]) * share
      lens.projectionMatrix.elements[8]! -= centre.x * wide + wide - 1
      lens.projectionMatrix.elements[9]! -= centre.y * tall + 1 - tall
      lens.projectionMatrixInverse.copy(lens.projectionMatrix).invert()
      lens.updateMatrixWorld()
      const fading = view === 'ride' && arrived && rest.position.length() + rest.target.length() > 0
      return !near || opening > 0 || !settled || fading
    },
  }
}
