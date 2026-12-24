# HELIOS dashboard

When is a computer in orbit really exposed to a solar storm? The page replays measured proton
storms over the orbits of two satellites, Suncatcher M1 and Starcloud-1.

```
npm ci
npm run dev          # http://localhost:5173/helios-space-weather/
npm test             # physics, data and texts, no network
npm run typecheck
npm run build && npm run preview
npm run screenshots  # needs the preview running, writes screenshots/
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
  wide. A thin veil that is not cloud remains over eastern Australia and the Andes.

Libraries: three.js and satellite.js, MIT. Licence texts are in `public/assets/`.
