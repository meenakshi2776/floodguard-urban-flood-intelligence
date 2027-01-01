# Limitations

FloodGuard is informational. It does not issue warnings, guarantee that a place is safe, or replace IMD, NDMA, CWC or local authorities.

## Data

- Rainfall is a modelled average over 10 to 25 km. Short cloudbursts, the main cause of street flooding, are smoothed out.
- The flood record is incomplete, covers whole districts and stops in 2023. Reporting rose sharply after 2020, so a rise in events is partly a change in record-keeping.
- After repair, some single-day entries in 2017–2020 could still have the wrong date. Only multi-day entries can be checked against their duration.
- Drains, pumps, tides, dams, land use, soil and construction are not represented.

## Risk model

- Ten cities only. Elsewhere the app shows "Insufficient Data".
- It is about as good as ranking days by rainfall. Its value is in turning rain into categories with a known event rate.
- "Recent days and forecast" uses a service that mixes weather models, which differ from the archive used in training. That adds error not measured in the test.
- What-if results assume area-average rain. A gauge reading will look more extreme to the model than it should.

## Forecasts

- Monthly rainfall months ahead is mostly the seasonal pattern. Over ten cities, no method clearly beat a plain monthly average (about 44 mm mean error).
- The 80% ranges held 58% to 81% of test months, depending on the city. Treat them as too narrow.
- A rainfall forecast is not a flood forecast.

## Area comparison

The "things to look into" use fixed cut-offs: elevation of 15 m or less, slope below 0.5%, at least one day a year of 64.5 mm or more, and at least 1% of the district mapped as flooded. They are prompts for further checking, not a score.

## Community reports

- Anyone can submit a report. "Verified" means FloodGuard's moderator found it credible, not that an authority confirmed it.
- Reports are not sent to any municipal body.
- Without a configured database, reports are lost when the app restarts.

## Routes

Distances and times assume normal roads without traffic. Flooding and closures are unknown, and having no reports along a route says nothing about its condition.
