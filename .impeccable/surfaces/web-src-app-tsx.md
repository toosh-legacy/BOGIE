---
version: 1
slug: "web-src-app-tsx"
primary_target: "web/src/App.tsx"
related_targets: []
---

# BOGIE web app (inspection + review surface)

Scope: Vite + React app in `web/`, reading Python-exported run data. Mode: Operate.
Audience/job: reviewers skim the loop in minutes; the author inspects designs, failures and repairs daily.
Content: schematics (side/top SVG), mission results, runs, repair traces. Never fabricate numbers: views read exported data only; empty state when a run has not been produced.

## Direction contract

THESIS: A rover is judged by the ground it crossed. Every design is read against its traverse, not as a score card. Refuses the grey dev-dashboard grid of KPI tiles.
OWN-WORLD: A planetary geologic map sheet. Warm map-paper ground with an ochre-tinted shell rail; terrain-unit tints (ochre, rust, sage, basalt slate) as data series; contour-brown hairlines as rules; ink-black linework for schematics. One workhorse grotesque for UI, tabular figures for data, small caps for map-legend labels. State is carried by line form first (solid route = traversed, dashed = predicted, stop-bar + rust = failed) and colour second.
STORY: The visitor sees candidate rovers as drawings, sees where each one died on the traverse, sees that predictions and truth disagree, and trusts the simulator.
FIRST VIEWPORT: Left rail: BOGIE wordmark, views (Gallery, Runs, Repairs, Catalog), run selector with seed + catalog version. Main: filter bar (mission, failure mode, sort), then a dense grid of design sheets: side schematic, below it a full-width traverse elevation strip with the route drawn to where it stopped, then hash / mass / score / failure mode in a legend row. Selecting a sheet opens a detail pane with side+top views and the energy trace.
FORM: Geologic map sheet; candidate 4 of 7 on the grounded list; seed:5ee99e40833f5a63.
SIGNATURE: Traverse strip: the terrain elevation profile under every design, with the rover's route inked along it and terminating at the failure point with a stop-bar and failure-mode code, like a mapped traverse line ending at a station mark.

Raises (from declined challengers): state by line form not hue (spectrogram rail); re-ranking preserves row identity and animates in place (gate board); one type size per density tier, rank by weight and case (timetable).

Unresolved: dark theme scene (night review at a desk lamp) to be derived from the same map materials.
