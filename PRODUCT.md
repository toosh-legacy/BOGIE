# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python core (`src/rover_sim`) does all physics, ML and search. It exports run data (JSON manifests plus SVG schematics) that a **Vite + React** app in `web/` reads and renders. The Python side can also write a minimal static HTML and PNG contact sheet for tests and the README. No backend server is required: the web app reads exported files.

## Users

Two audiences, weighted equally:

- **Reviewers** (for example engineers or founders at a design-automation company), skimming the README and the galleries in about five minutes to judge whether the engineering is sound and honest.
- **The author (Tushaar)**, while iterating: inspecting search runs, failed designs and repairs day to day, and preparing for a technical deep-dive.

## Product Purpose

BOGIE (Bayesian Optimization of Ground-vehicle Integrated Equipment) is a rover schematic planning simulator. It assembles rovers from a parts catalog seeded from flown rovers. Each candidate is drawn as a 2D engineering schematic and scored by a physics mission simulator. A PyTorch surrogate learns to score candidates fast, and a search loop proposes, evaluates, selects and retrains. Success means a reviewer can see the whole loop, and its headline experiment, from the pages without running code.

## Positioning

The output is a drawing, not just a score. Every schematic is generated from the same parameters the simulator scores, so what you see is exactly what was simulated. The headline experiment is honest about failure: naive surrogate-guided search exploits model error, and closed-loop validation against the simulator fixes it.

## Operating Context

- Runs are seeded and land in `runs/<timestamp>-<hash>/` with config, catalog version, model version and results.
- Visual surfaces planned: schematic gallery (contact sheet of designs with hash, score, mass and failure mode), collapse plot (predicted vs true score), Run A vs Run B comparison, repair gallery (before/after with diff), and a three.js 3D viewer (stretch).
- Used on a laptop and in a README on GitHub.

## Capabilities and Constraints

- Local-first. No API keys are needed for anything visual.
- Physics limits must be stated wherever results are shown: no real terramechanics, no dust storms, rigid body, no wheel wear.
- Catalog figures that are estimates are flagged as such. The UI must not present them as published facts.
- Open: the final mission spec (Mars rocky traverse is the working default).

## Brand Commitments

- Name: BOGIE, after the rocker-bogie suspension.
- No existing brand assets. The engineering-drawing feel of the schematics is the identity anchor.
- Must not imitate any real company's branding (the project is adjacent to Nostia's design loop and must not borrow its look).

## Evidence on Hand

- Parts catalog with sources: `catalog/v1/parts.yaml`, `catalog/v1/rovers.yaml`.
- Schematics rendered from real rover reconstructions (`rover_sim.geometry.schematic`).
- Simulation, surrogate and search results are not produced yet. Do not fabricate scores, plots or benchmark numbers in any page.

## Product Principles

1. The simulator is ground truth. Any model output shown next to it is labelled as a prediction.
2. Show the drawing. Every design is visible as a schematic, not reduced to a row of numbers.
3. Honest results. Negative results and model limits are shown, not hidden.
4. Reproducible by construction. Every view names the seed, catalog version and run it came from.
