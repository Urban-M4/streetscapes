# Sky view in Paris

## Interactive map

How much of the sky can you see from the streets of Paris? This interactive map fades a painted sky wherever the streets are more enclosed. Where the painting stays, the streets are more open. It uses about 2,450 complete 360° street photos from [Panoramax](https://panoramax.fr).

<style>
  .map-button { --edge: #14284b; --shadow: #14284b; }
  [data-md-color-scheme="slate"] .map-button { --edge: #d9eaf4; --shadow: #3f8fc9; }
  .md-typeset a.map-button { display: inline-flex; align-items: center; gap: .6rem; margin: .2rem 0 .6rem; padding: .6rem 1.3rem;
    border: 3px solid var(--edge); background: #f0503c; box-shadow: 6px 6px 0 var(--shadow); color: #fff; font-size: 1rem; font-weight: 700;
    transition: transform .1s, box-shadow .1s; }
  .md-typeset a.map-button:is(:hover, :focus-visible) { background: #d93f2c; color: #fff; transform: translate(-2px, -2px); box-shadow: 8px 8px 0 var(--shadow); }
  .md-typeset a.map-button:active { transform: translate(5px, 5px); box-shadow: 1px 1px 0 var(--shadow); }
  .map-button svg { width: .9rem; fill: currentcolor; }
</style>

<a class="map-button" href="../paris_sky_map.html"><svg viewBox="0 0 16 18" aria-hidden="true"><path d="M1 1L15 9L1 17Z"/></svg>Explore the map</a>

[![The painted sky over Paris, faded where the streets are enclosed and hatched where there are too few photos](paris-sky-view-banner.jpg)](paris_sky_map.html)

*A capture from the interactive map (credits: [IGN](https://geoservices.ign.fr) (Licence Ouverte 2.0), [OpenFreeMap](https://openfreemap.org), [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors).*

!!! note
    The map is an illustration more than a scientific measurement. Contrasts are stretched for effect, areas are averaged and the sky view measure is simplified.

## Measuring the sky

The `streetscapes` software segments each photo, and the map uses the share of the view above the horizon that is sky. Each row of the photo is weighted by the cosine of its angle above the horizon, so that every direction counts equally. This is not the standard 'Sky View Factor (SVF)' measure, which gives sky near the horizon less weight than sky overhead.

*Photos by [Panoramax](https://panoramax.fr) contributors (CC BY-SA 4.0 / Licence Ouverte 2.0). Map credits are on the map itself.*

## Accompanying code

The code and the steps to reproduce it are in
[`exploratory_work/paris_open_view`](https://github.com/Urban-M4/streetscapes/tree/main/exploratory_work/paris_open_view).
