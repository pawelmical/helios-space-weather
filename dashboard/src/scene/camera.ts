import * as T from 'three'

export type View = 'earth' | 'ride' | 'goes' | 'helios'
export type Turn = { yaw: number, pitch: number }
type Goal = { position: T.Vector3, target: T.Vector3, up: T.Vector3, fov: number }

const { clamp, damp } = T.MathUtils
const UP = new T.Vector3(0, 1, 0)

// Resting places as angles around the target. `span` is the distance on a wide screen.
const REST = {
  earth: { azimuth: .99, elevation: .62, span: 5.1, narrow: 5.6, fov: 32, target: [0, 0, 0] },
  goes: { azimuth: -.48, elevation: .36, span: 16.5, narrow: 17, fov: 32, target: [0, 0, 0] },
  helios: { azimuth: -.72, elevation: .74, span: 3.7, narrow: 3.9, fov: 30, target: [.42, -.02, 0] },
} as const

function resting(view: keyof typeof REST, turn: Turn, aspect: number, sun: T.Vector3): Goal {
  const { azimuth, elevation, span, narrow, fov, target } = REST[view]
  // Near Earth the camera keeps its place relative to the Sun, so the day side stays in view.
  // On an upright screen GOES has to stand closer to the middle.
  const base = view === 'helios' ? azimuth : (view === 'goes' && aspect < 1.2 ? -.18 : azimuth) + Math.atan2(sun.z, sun.x)
  const around = base + turn.yaw, above = clamp(elevation + turn.pitch, view === 'helios' ? .08 : -1.3, 1.45)
  const distance = aspect < 1.2 ? narrow / Math.min(1, aspect * 1.02) : span
  const centre = new T.Vector3(...target)
  return {
    position: new T.Vector3(Math.cos(above) * Math.cos(around), Math.sin(above), Math.cos(above) * Math.sin(around))
      .multiplyScalar(distance).add(centre),
    target: centre, up: UP, fov,
  }
}

type Ride = { behind: T.Vector3, ahead: T.Vector3, here: T.Vector3 }

// Just behind and above the satellite, looking along its path to the horizon.
function riding({ behind, ahead, here }: Ride, turn: Turn): Goal {
  const up = here.clone().normalize(), target = ahead.clone().setLength(.98)
  const side = new T.Vector3().crossVectors(up, target).normalize()
  target.applyAxisAngle(up, turn.yaw * .6).addScaledVector(up, turn.pitch * .4)
  return { position: behind.clone().setLength(behind.length() + .1).addScaledVector(side, .03), target, up, fov: 52 }
}

export function createCamera() {
  const lens = new T.PerspectiveCamera(32, 1, .01, 90)
  const now: Goal = { position: new T.Vector3(), target: new T.Vector3(), up: UP.clone(), fov: 32 }
  let current: View | undefined, arrived = false
  const turnBetween = new T.Quaternion(), still = new T.Quaternion()

  return {
    lens,
    // True while the camera is still travelling.
    move(view: View, turn: Turn, ride: Ride, sun: T.Vector3, aspect: number, elapsed: number, cut: boolean) {
      const goal = view === 'ride' ? riding(ride, turn) : resting(view, turn, aspect, sun)
      // The concept is another scene, so there is no path to it.
      const jump = cut || !current || (view === 'helios') !== (current === 'helios')
      if (view !== current) arrived = false
      current = view
      const locked = view === 'ride' && arrived
      const share = jump || locked ? 1 : 1 - Math.exp(-4.2 * elapsed)
      const from = now.position.length(), to = goal.position.length()
      if (share === 1) now.position.copy(goal.position)
      else {
        // Travel around the globe, never through it.
        turnBetween.setFromUnitVectors(now.position.clone().normalize(), goal.position.clone().normalize())
        now.position.applyQuaternion(still.identity().slerp(turnBetween, share)).setLength(damp(from, to, 4.2, elapsed))
      }
      now.target.lerp(goal.target, share)
      now.up.lerp(goal.up, share).normalize()
      now.fov += (goal.fov - now.fov) * share
      const near = now.position.distanceTo(goal.position) < (view === 'ride' ? .02 : .002) && now.target.distanceTo(goal.target) < .01
      if (near) arrived = true
      lens.up.copy(now.up)
      lens.position.copy(now.position)
      lens.fov = now.fov
      lens.aspect = aspect
      lens.lookAt(now.target)
      lens.updateProjectionMatrix()
      lens.updateMatrixWorld()
      return !near
    },
  }
}
