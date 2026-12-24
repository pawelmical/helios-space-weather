// What is given up, in this order, when the device cannot keep up.
export const STEPS = [
  { glow: true, sharpness: 1, detail: true, streaks: 1 },
  { glow: false, sharpness: 1, detail: true, streaks: 1 },
  { glow: false, sharpness: .8, detail: true, streaks: 1 },
  { glow: false, sharpness: .64, detail: false, streaks: 1 },
  { glow: false, sharpness: .51, detail: false, streaks: .5 },
] as const
const SLOW_MS = 24 // about 42 pictures a second

// Watches the time between pictures. It never climbs back within a visit, unless all steps bring
// nothing: then the screen itself is limited, for example to 30 pictures a second in a battery
// saver, and full quality costs nothing.
export function createSaver() {
  let level = 0, gaps: number[] = [], time = 0, first = 0, doubts = 0, settled = false
  const clear = () => { gaps = []; time = 0 }
  return {
    get level() { return level },
    // After a one-off effort, such as new maps, the count starts again.
    rest() { clear(); doubts = 0 },
    // Takes the seconds since the last picture, 0 after a rest. True when the level has changed.
    watch(seconds: number) {
      if (settled) return false
      if (!seconds) { clear(); return false }
      gaps.push(seconds * 1000)
      time += seconds
      if (gaps.length < 45 && (gaps.length < 8 || time < 1.8)) return false
      // The middle value, so that a few long gaps do not count as a slow device.
      const usual = gaps.sort((a, b) => a - b)[gaps.length >> 1]!
      clear()
      if (usual <= SLOW_MS) { doubts = 0; return false }
      // The start of a visit is often uneven. The first step needs two slow spells in a row.
      if (!level && ++doubts < 2) return false
      first ||= usual
      if (level < STEPS.length - 1) { level++; return true }
      settled = true
      if (usual <= first * .9) return false
      level = 0
      return true
    },
  }
}
