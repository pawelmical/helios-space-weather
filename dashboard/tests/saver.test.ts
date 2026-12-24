import test from 'node:test'
import assert from 'node:assert/strict'
import { createSaver, STEPS } from '../src/scene/saver.ts'

// Levels reached when a picture takes as long as `cost` says for each level.
function run(cost: (level: number) => number, seconds: number) {
  const saver = createSaver(), levels = [0]
  for (let time = 0; time < seconds;) {
    const gap = cost(saver.level)
    time += gap
    if (saver.watch(gap)) levels.push(saver.level)
  }
  return levels
}

test('a fast device keeps everything', () => assert.deepEqual(run(() => 1 / 60, 60), [0]))

test('a slow device gives up glow first and streaks last', () => {
  assert.deepEqual(run(level => .1 - level * .015, 60), [0, 1, 2, 3, 4])
  assert.deepEqual(STEPS.map(({ glow, sharpness, detail, streaks }) => [glow, sharpness < 1, !detail, streaks < 1].map(Number).join('')),
    ['1000', '0000', '0100', '0110', '0111'])
})

test('it stops at the first level that is fast enough', () => {
  assert.deepEqual(run(level => level < 2 ? .04 : .015, 60), [0, 1, 2])
})

test('a screen limited to 30 pictures a second gets full quality back', () => {
  assert.deepEqual(run(() => 1 / 30, 60), [0, 1, 2, 3, 4, 0])
})

test('it also reacts at two pictures a second', () => {
  assert.deepEqual(run(level => level ? .015 : .5, 60), [0, 1])
})

test('a rough start alone costs nothing', () => {
  const saver = createSaver()
  for (let i = 0; i < 900; i++) assert.equal(saver.watch(i < 10 ? .25 : 1 / 60), false)
})

test('one long pause is not a slow device, and a rest starts the count again', () => {
  const saver = createSaver()
  for (let i = 0; i < 600; i++) assert.equal(saver.watch(i === 20 ? 2 : i % 40 ? 1 / 60 : 0), false)
})
