# HELIOS dashboard

When is a computer in orbit really exposed to a solar storm? The page replays measured proton
storms over the orbits of two satellites, Suncatcher M1 and Starcloud-1.

```
npm ci
npm run dev          # http://localhost:5173/helios-space-weather/
npm test             # physics, data and texts, no network
npm run typecheck
npm run build && npm run preview
npm run test:browser # Chromium and WebKit on the built page, with axe; once: npx playwright install chromium webkit
npm run screenshots  # needs the preview running, writes screenshots/
npm run share-picture # needs the preview running, writes public/share.jpg, the picture that links show
```

| Folder | Content |
|---|---|
| `src/physics/` | Pure functions: field, orbits, flux, exposure, viewing angles |
| `src/data/` | Storm files, orbital elements, live NOAA feed |
| `src/scene/` | three.js scene, loaded separately. The snow on the camera is `snow.ts`, the shelter edge `curtain.ts` |
| `src/ui/` | Timeline (`comb.ts` cuts the teeth), panels and texts |
| `public/data/` | Three storms and an orbit snapshot |

Past storms always use the saved orbits in `public/data/elements.json`. Only "Live now" asks
CelesTrak, at most every two hours.

A slow device gives things up in a fixed order: glow, sharpness, detail, proton streaks
(`src/scene/saver.ts`).

`.github/workflows/pages.yml` checks every pull request that touches this folder and publishes
the page to GitHub Pages from `main`.

`../tools/fetch_storms.py` rebuilds the storm files and `../tools/build_earth_map.py` the map.

## Where things come from

From the portfolio of the same author (`pawelmical.me`, `src/scenes/helios/`):

- copied with small changes: `blend.ts`, `glsl.ts`, `stroke.ts`, `sun.ts`
- reworked: `earth.ts`, `spacecraft.ts`, `sky.ts` (stars), `constellation.ts` (positions only), the frame loop and input of `scene.ts`,
  the handling of missing WebGL (`stage.ts`), colours and type in `styles.css`

Data: NOAA NCEI, NOAA SWPC and CelesTrak. Font: Mona Sans, OFL.

Earth maps, all by NASA ([media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)):

- day: Blue Marble Next Generation, December 2004, Reto Stöckli, NASA Earth Observatory
- night: Black Marble 2016, NASA Earth Observatory
- clouds: worked out from two maps of SVS animation 3615, one with clouds and one without,
  NASA/Goddard Space Flight Center Scientific Visualization Studio. The clear map is only 2048 px
  wide. Cover below 42% is cut off, because it also holds cold ground that the source takes for
  cloud. Over the high Andes that ground is as bright as real cloud and remains.

Libraries: three.js and satellite.js, MIT. Licence texts are in `public/assets/`.
