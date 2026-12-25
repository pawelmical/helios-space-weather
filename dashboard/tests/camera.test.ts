import test from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { createCamera, type Frame, type View } from '../src/scene/camera.ts'

const sun = new Vector3(.3, -.39, .87).normalize(), turn = { yaw: 0, pitch: 0 }
const TALL: Frame = { width: 1470, height: 489, left: 500, bottom: 58 }, LOW: Frame = { ...TALL, height: 470 }
const SPOTS = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]].map(spot => new Vector3(...spot))
const around = (minute: number) => new Vector3(Math.cos(minute * .066), 0, Math.sin(minute * .066)).multiplyScalar(1.08)

// A camera with a clock of its own. `speed` is how many minutes the satellite flies in a second.
function start(view: View, frame: Frame, speed = 0) {
  const camera = createCamera()
  let time = 0
  const step = (to: View, size: Frame, seconds: number, cut = false) => {
    time += seconds
    const minute = time * speed
    return camera.move(to, turn, { here: around(minute), behind: around(minute - 2.6), ahead: around(minute + 9.4) }, sun, size, seconds, cut)
  }
  step(view, frame, 0, true)
  return { camera, step, here: () => around(time * speed) }
}
type Run = ReturnType<typeof start>
const places = ({ camera }: Run, { width, height }: Frame) => SPOTS.map(spot => {
  const { x, y } = spot.clone().project(camera.lens)
  return [(x + 1) / 2 * width, (1 - y) / 2 * height] as const
})
type Places = ReturnType<typeof places>
const apart = (a: Places, b: Places) => Math.max(...a.map(([x, y], i) => Math.hypot(x - b[i]![0], y - b[i]![1])))

test('a lower picture does not move the globe at once, and the camera ends where a new one starts', () => {
  for (const [name, view, travel] of [['at rest', 'earth', 0], ['the ride', 'ride', 0], ['on the way to GOES', 'goes', 12]] as const) {
    const run = start(travel ? 'earth' : view, TALL)
    for (let i = 0; i < travel; i++) run.step(view, TALL, 1 / 60)
    let before = places(run, TALL)
    run.step(view, LOW, 0)
    assert.ok(apart(before, places(run, LOW)) < .01, `${name}: moved by ${apart(before, places(run, LOW))} px`)
    let moving = true, pictures = 0
    while (moving && pictures++ < 600) {
      before = places(run, LOW)
      moving = run.step(view, LOW, 1 / 60)
      if (!travel) assert.ok(apart(before, places(run, LOW)) < 5, `${name}: a jerk on the way`)
    }
    assert.ok(!moving, `${name}: comes to rest`)
    assert.ok(apart(places(run, LOW), places(start(view, LOW), LOW)) < 1, `${name}: ends elsewhere`)
  }
})

test('a new size during the opening does not move the globe at once', () => {
  const run = start('earth', TALL)
  run.camera.open()
  for (let i = 0; i < 90; i++) run.step('earth', TALL, 1 / 60)
  const before = places(run, TALL)
  run.step('earth', LOW, 0)
  assert.ok(apart(before, places(run, LOW)) < .01)
})

test('a cut puts everything in place at once, also after a large change', () => {
  const upright: Frame = { width: 390, height: 367, left: 0, bottom: 0 }, flat: Frame = { width: 844, height: 195, left: 0, bottom: 0 }
  const run = start('earth', upright)
  run.step('earth', flat, 0, true)
  assert.ok(apart(places(run, flat), places(start('earth', flat), flat)) < 1e-6)
  assert.equal(run.step('earth', flat, 1 / 60), false)
})

test('the camera catches up with Suncatcher M1 without a jerk and then keeps its place', () => {
  const speed = 1 / 60 // real time, as in the live view
  const run = start('earth', TALL, speed), away = () => run.camera.lens.position.distanceTo(run.here())
  const steps: number[] = []
  let moving = true
  while (moving && steps.length < 900) {
    const before = run.camera.lens.position.clone()
    moving = run.step('ride', TALL, 1 / 60)
    steps.push(before.distanceTo(run.camera.lens.position))
  }
  assert.ok(!moving, 'it arrives')
  steps.forEach((step, i) => { if (i > 30) assert.ok(step < steps[i - 1]! * 1.5 + 1e-4, `picture ${i}: ${steps[i - 1]} and then ${step}`) })
  assert.ok(Math.abs(away() - new Vector3().subVectors(start('ride', TALL).camera.lens.position, around(0)).length()) < 1e-4, 'the place of a new camera')
})
