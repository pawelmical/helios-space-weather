import test from 'node:test'
import assert from 'node:assert/strict'
import { snowfall } from '../src/scene/snow.ts'

test('snow grows with the measured flux and stops without protons', () => {
  const area = 1280 * 500
  assert.equal(snowfall(0, area), 0)
  assert.equal(snowfall(1, area), 0)
  const amounts = [10, 100, 1000, 10_000, 29_500].map(pfu => snowfall(pfu, area))
  amounts.reduce((less, more) => { assert.ok(more > less); return more })
  assert.equal(snowfall(1e6, area), snowfall(10 ** 4.5, area))
})

test('a small picture gets fewer hits, not denser ones', () => {
  assert.ok(Math.abs(snowfall(10_000, 160_000) * 4 - snowfall(10_000, 640_000)) <= 4)
})
