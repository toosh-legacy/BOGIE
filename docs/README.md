# Documentation

| Document | What it is |
|---|---|
| [`architecture.md`](architecture.md) | Module map: the design loop and its data flow, what each subpackage owns, and how to add a mission, a part slot or a simulator tier |
| [`status.md`](status.md) | Where the project stands now: what is built, test count, headline results, open decisions |
| [`learning/`](learning/README.md) | The course: one guide per stage, in reading order, covering concepts, decisions and where each model breaks |
| [`exploration_hazards.md`](exploration_hazards.md) | Everything that can stop a rover on any body, which of it BOGIE models, and how the simulation works |
| [`data_provenance.md`](data_provenance.md) | Where every physical number comes from, and whether it was verified, corrected or estimated |
| [`data_corpus.md`](data_corpus.md) | The training corpus (sampling strategies, sharding, how to rebuild it) and the real-world data importers |
| [`design/`](design/) | Design history: the original idea draft and the build spec the project was executed from. Kept as written; the code has moved on |
| [`img/`](img/) | Figures and the MuJoCo drive GIF used by the README (newer figures are linked straight from `runs/summaries/`) |

Elsewhere in the repository:

- [`../README.md`](../README.md): overview, quickstart, results.
- [`../CONTRIBUTING.md`](../CONTRIBUTING.md): setup, conventions and ground rules.
- [`../BLOCKERS.md`](../BLOCKERS.md): negative results and open problems, with numbers.
- [`../scripts/README.md`](../scripts/README.md): every experiment script and what it writes.
- [`../runs/README.md`](../runs/README.md): the layout of run folders.
- `../PRODUCT.md`: product and design brief for the web viewer, read by the design tooling.
