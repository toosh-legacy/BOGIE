# runs/

Each seeded run writes `runs/<timestamp>-<kind>-<config hash>/` (config, catalog version, model version, git commit, results; see `rover_sim.data.runs.new_run`). Run folders are gitignored; small summaries go in `runs/summaries/`.
