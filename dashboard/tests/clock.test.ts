import test from 'node:test'
import assert from 'node:assert/strict'
import { createClock } from '../src/clock.ts'
import { near } from './files.ts'

test('ten seconds stay ten seconds at any frame rate', () => {
  for (const rate of [120, 60, 20, 10, 3, 1]) {
    const clock = createClock()
    let seconds = 0
    for (let i = 0; i <= 10 * rate; i++) seconds += clock.step(5000 + i * 1000 / rate)
    near(seconds, 10, 1e-6, `${rate} pictures a second`)
  }
})

test('time spent resting is not replayed', () => {
  const clock = createClock()
  assert.equal(clock.step(1000), 0)
  near(clock.step(1100), .1, 1e-9, 'one step')
  clock.rest()
  assert.equal(clock.step(60_000), 0)
  assert.equal(clock.step(3_600_000), 2) // a computer that slept
})
