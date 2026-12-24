const LONGEST = 2 // seconds. A longer gap is a computer that slept, not a slow picture.

// Real seconds between two pictures, however many pictures the device can draw. After `rest` the
// next step starts from zero, so time spent paused or in the background is not replayed.
export function createClock() {
  let last: number | null = null
  return {
    step(now: number) {
      const seconds = last === null ? 0 : Math.max(0, now - last) / 1000
      last = now
      return Math.min(LONGEST, seconds)
    },
    rest() { last = null },
  }
}
