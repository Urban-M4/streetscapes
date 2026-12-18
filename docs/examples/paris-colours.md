# The colours of Paris

## Interactive map

How do the trees and plants of Paris change colour through the year? This interactive map shows them month by month, using
the colours in about 5,700 street photos from [Panoramax](https://panoramax.fr).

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

<a class="map-button" href="../paris_colours_map.html"><svg viewBox="0 0 16 18" aria-hidden="true"><path d="M1 1L15 9L1 17Z"/></svg>Explore the map</a>

[![Two hexagon maps of Paris, coloured by its trees and plants in January and June](paris-colours-banner.png)](paris_colours_map.html)

*Simplified captures from the interactive map, showing the colours of trees and plants in Paris in January and June.*

!!! note
    The map is an illustration more than an accurate geographical map of Paris. Positions are approximate, and the colours are brightened.

## From photos to colour palettes

![A street photo, its building and vegetation masks, and the two palettes](paris-colours-extraction.jpg)

*Example of the extraction process from a street photo.*

The `streetscapes` software picks out the vegetation (green) and buildings (pink) in each photo, removing deep shadow and bright sky (yellow). This was done for ~7,500 photos, of which ~5,700 had enough vegetation to use. The map then shows the colours of the vegetation, month by month.

*Example photo: [overflorian via Panoramax](https://panoramax.openstreetmap.fr/#focus=pic&pic=09d33b9c-0f4e-44b9-a499-33f165449714),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Resized, with masks and palettes added; the result is under
the same licence. Map credits are on the map itself.*

## Accompanying code

The code and the steps to reproduce it are in
[`exploratory_work/paris_colours`](https://github.com/Urban-M4/streetscapes/tree/main/exploratory_work/paris_colours).
