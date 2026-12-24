import { SHELTER_EDGES } from '../physics/field.ts'
import type { Storm } from '../physics/flux.ts'
import type { Summary } from '../replay.ts'
import { day, moment, time } from './copy.ts'
import { el } from './dom.ts'

const REPOSITORY = 'https://github.com/pawelmical/helios-space-weather/blob/main/'
const link = (text: string, href: string) => el('a', { href }, text)
type Part = string | Node
const p = (...parts: Part[]) => el('p', {}, ...parts)
const list = (...items: Part[][]) => el('ul', {}, ...items.map(parts => el('li', {}, ...parts)))
const block = (title: string, ...body: Node[]) => el('section', {}, el('h3', {}, title), ...body)
const at = (stamp: string) => { const date = new Date(stamp); return `${day(date)}, ${time(date)}` }

const exact = (value: number) => `${Math.round(value).toLocaleString('en-US')} pfu`

function table(caption: string, head: string[], rows: Part[][]) {
  const cells = (row: Part[]) => row.map((cell, i) => i ? el('td', {}, cell) : el('th', { scope: 'row' }, cell))
  return el('div', { class: 'scroll', tabindex: '0', role: 'region', 'aria-label': caption },
    el('table', {}, el('caption', {}, caption),
      el('thead', {}, el('tr', {}, ...head.map(text => el('th', { scope: 'col' }, text)))),
      el('tbody', {}, ...rows.map(row => el('tr', {}, ...cells(row))))))
}

// Say where our numbers differ from the NOAA event list. We do not know why, so we do not guess.
function differences(storm: Storm) {
  const { noaa, onset, peak10 } = storm
  if (noaa.onset === onset && noaa.peakPfu === peak10.pfu) return []
  return [p(`${storm.title}: the `, link('NOAA event list', noaa.url),
    ` gives a peak of ${exact(noaa.peakPfu)} and a start at ${time(new Date(noaa.onset))}. The data file gives ${exact(peak10.pfu)} and ${time(new Date(onset))}. This page shows the values from the file. We have not found the cause of the difference.`)]
}

export function createAbout(host: HTMLElement, storms: Storm[], snapshot: { retrieved: string }) {
  const exposure = el('div')
  host.replaceChildren(
    el('h2', { id: 'about-title' }, 'How this works'),
    p('Solar storms throw fast protons at Earth. The magnetic field turns most of them away, except around the poles. This page takes protons that were really measured, flies two real satellites through them and shows when each one leaves the shelter.'),
    block('The data',
      p('Protons come from the archive of ', link('NOAA NCEI', 'https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/'), ' in averages of 5 minutes. All times are UTC. Alert level is 10 pfu for protons above 10 MeV.'),
      table('Measured storms', ['Storm', 'Above alert level from', 'Peak above 10 MeV', 'Peak above 100 MeV', 'Measured by'], storms.map(storm => [
        storm.title, at(storm.onset), `${exact(storm.peak10.pfu)}, ${at(storm.peak10.time)}`,
        `${exact(storm.peak100.pfu)}, ${at(storm.peak100.time)}`, link(storm.spacecraft, storm.source.url)])),
      ...storms.flatMap(differences),
      p(`Orbits come from `, link('CelesTrak', 'https://celestrak.org/'), `. Past storms always use the elements saved on ${moment(new Date(snapshot.retrieved))}, so their numbers stay the same. They are flown as if the storm came that day, at its own time of day.`),
      p('Live now uses the ', link('NOAA SWPC feed', 'https://services.swpc.noaa.gov/json/goes/primary/integral-protons-3-day.json'), ' and current elements from CelesTrak. If one of them does not answer, the page says so.')),
    block('Where the shelter ends',
      p('The page follows the magnetic field line through the satellite down to the ground. The latitude where it lands tells how open the field is there. Beyond the shelter edge the satellite counts as exposed. The field is a tilted dipole with the pole from ', link('IGRF-14', 'https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt'), '.'),
      p(`${SHELTER_EDGES.map(({ name, edge }) => `${name}: ${edge}°`).join('. ')}. These are three scenarios, not measurements of the storms shown here. The range follows satellite data in `, link('arXiv:1611.08171', 'https://arxiv.org/abs/1611.08171'), '. It gives 66.5° for 16 MeV protons on the day side in a calm field, and lowest values of 58° on the day side and 56° on the night side.'),
      exposure,
      p('Hours of exposure are a model estimate. A fixed edge probably makes them too high: the same study warns that it overestimates the energy that protons bring into the atmosphere.')),
    block('What is simplified', list(
      ['One shelter edge is used for all energies and for the whole storm.'],
      ['The South Atlantic Anomaly, cosmic rays and error counts are not included. Exposed does not mean that a computer failed.'],
      ['Old storms are flown on the orbits of December 2026. Neither satellite was in space at that time.'],
      ['Proton streaks and the shapes and sizes of the satellites are illustrative. So is the place of the GOES satellite on its ring.'],
      ['The clouds are not the weather of the storm. They come from one NASA map with data from July 2007, which has no clouds near the poles. Over the high Andes part of what looks like cloud is cold ground, and the thinnest clouds are missing everywhere. A faint light is added to the night side.'],
      ['The timeline has a logarithmic scale. A pass drawn twice as high does not mean twice the flux.'],
      ['In the HELIOS view the angles are true, but sizes and the distance to L1 are not. The tilt of the Sun’s axis is left out, so angles are given as “about”. The moment when the flare lights up is illustrative.'])),
    block('Snow on the camera',
      p('In the Suncatcher view white dots and lines appear when the satellite leaves the shelter during a storm. The more protons were measured, the more of them. This happens to real cameras: in October 2003 the images of the SOHO probe filled with such a ', link('snowstorm', 'https://soho.nascom.nasa.gov/hotshots/2003_10_28/'), '. ESA shows ', link('one of these images', 'https://www.esa.int/ESA_Multimedia/Images/2016/12/Impact_of_a_solar_storm_28_October_2003'), '. Our effect is illustrative. It is not a picture from Suncatcher M1.')),
    block('The HELIOS concept',
      p('HELIOS is an idea for a mission. No HELIOS satellite is flying. The view shows what three observers could see during the storms above.'),
      list(
        ['L1 measures protons where they pass, at almost the same time as they reach Earth. Fast electrons can arrive there 30 to 90 minutes before the protons (', link('STEREO science story, 2024', 'https://stereo-ssc.nascom.nasa.gov/publications/science_stories/STEREO_Posner_etal2024.pdf'), '). This does not promise a warning for every storm.'],
        ['L4 looks at the side of the Sun whose magnetic field lines lead to Earth. Regions from 30° east to 150° west are best observed from there (', link('arXiv:2408.04208', 'https://arxiv.org/abs/2408.04208'), ').'],
        ['L5 sees active regions days before they turn to Earth. ESA expects “up to four to five days for certain space weather effects” from its ', link('Vigil mission', 'https://www.esa.int/Space_Safety/Vigil/Vigil_mission_overview'), '.'],
        ['The magnetic path to Earth is drawn for a typical solar wind of 400 km/s. The real path changes from day to day. The drawn path does not start at the flare of the chosen storm.'],
        ['Flare positions come from the ', link('NOAA event list', storms[0]!.noaa.url), `: ${storms.map(({ title, noaa }) => `${title} ${noaa.flare.label}`).join(', ')}. For September 2017 `, link('arXiv:1902.03969', 'https://arxiv.org/abs/1902.03969'), ' gives S08W88. L5 could not see the flare from either position.'])),
    block('An earlier version', p('Version 2 of HELIOS contained results that turned out to be wrong. They are withdrawn and explained in the ', link('errata', REPOSITORY + 'legacy/v2/ERRATA.md'), '. Nothing from them is used here.')),
    block('Credits', p('Earth: NASA. Day map ', link('Blue Marble', 'https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/'), ' by Reto Stöckli, NASA Earth Observatory. Night map ', link('Black Marble 2016', 'https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/'), ', NASA Earth Observatory. Clouds worked out from ', link('two maps', 'https://science.nasa.gov/svs/equirectangular-projected-earth-for-largest-3/'), ' of the NASA/Goddard Space Flight Center Scientific Visualization Studio. NASA does not endorse this page. Font: Mona Sans (', link('licence', `${import.meta.env.BASE_URL}assets/OFL.txt`), '). Software: three.js (', link('licence', `${import.meta.env.BASE_URL}assets/Three-LICENSE.txt`), ') and satellite.js (', link('licence', `${import.meta.env.BASE_URL}assets/satellite.js-LICENSE.txt`), '). The page has no analytics and sets no cookies. Live now asks NOAA and CelesTrak directly and keeps orbits in this browser for two hours.')),
  )
  return {
    // Rows follow the storms, columns the three scenarios.
    showExposure(rows: { storm: Storm, summaries: Summary[] }[]) {
      exposure.replaceChildren(table('Suncatcher M1 beyond the edge while the flux is above alert level, model estimate',
        ['Storm', 'Above alert level', ...SHELTER_EDGES.map(({ name, edge }) => `${name}, ${edge}°`)],
        rows.map(({ storm, summaries }) => [storm.title, `${Math.round(summaries[0]!.hours)} h`,
          ...summaries.map(({ exposedHours, passes }) => `about ${Math.round(exposedHours)} h, ${passes} passes`)])))
    },
  }
}
