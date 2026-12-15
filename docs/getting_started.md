# Getting Started

This page provides a short overview of how to start working with **finchGE**.

---

## Getting Started Is Simple

finchGE is designed to be flexible, but getting started does not require much setup.
You can begin working with finchGE in **two primary ways**, depending on your goals:

- **Interactive usage** using a Jupyter notebook
- **Project-based usage** using the recommended finchGE experiment structure

Both approaches use the same underlying components; however, the experiment-style workflow is designed to provide better organized control and tooling for experiments.

To get started, create a finchGE project using the following command.
```bash
finchge new my_experiment --notebook
```

This will create a sample project with a starter notebook and a project for project-based workflow.

Use the `--template` option for different project templates. The following templates are available.

- `--template basic` (default template): StringMatch problem
- `--template nguyen`: Symbolic regression (Nguyen-6 benchmark)
- `--template keijzer`: Symbolic regression (Keijzer-6 benchmark)
- `--template quartic`: Symbolic regression (Koza Quartic benchmark)
- `--template multiplexer`: Boolean logic (Multiplexer-6 benchmark)
- `--template santafe`: Santa Fe Trail problem
- `--template maze`: Maze navigation problem
- `--template cartpole`: CartPole control problem

To see the list from the command line, run `finchge new --list-templates`.


---


## Interactive Usage (Jupyter)

For quick experimentation, learning, or exploratory research, you can use finchGE
directly inside a Jupyter notebook. In the sample project, find the notebook (```basic.ipynb```) in ```my_experiment/notebooks``` folder and follow along the notebook cells.

This approach provides maximum control and visibility into the evolutionary process.

See: [Examples - Interactive String Matching Example](examples.md)

---

## Project-Based Workflow

For larger or reproducible experiments, finchGE provides a recommended **project structure**.

A basic finchGE project looks like this:

```yaml
my_experiment/
├── README.md
├── main.py
├── config.yaml
├── grammar.bnf
└── logs/
```
Once the project is created using the ```finchge new NAME``` command, either open it in your preferred IDE or use ```finchge run``` to run it from the command line. This will create experiment outputs in the `logs` directory.

The figure below shows the whole workflow, the files `finchge new` creates, and the output folder of one real run.

<iframe src="../assets/figures/workflow.html" title="From finchge new to results" loading="lazy" style="width:100%; height:470px; border:0;"></iframe>

### Key Files

- **`README.md`**
  A short description of the generated example project.

- **`main.py`**
  Entry point for running the experiment. It sets up the fitness function, the
  mapper and the fitness evaluator, then runs GE. Custom fitness functions can be
  defined here or in a separate module imported by `main.py`.

- **`config.yaml`** (or `config.ini`)
  Defines the experiment configuration and evolutionary parameters such as population size, number of generations,
  mutation probability, crossover probability, and elite size.
  Using a config file makes experiments easy to reproduce and modify without
  changing code. `.yaml` and `.ini` configuration files are supported.
  For more information, check out [Configuration](configuration.md) section.

- **`grammar.bnf`**
  Defines the grammar used for genotype-phenotype mapping and constrains the search space.

---

The basic project layout presented here is a minimal example intended to illustrate finchGE usage.
In practice, experiments may adopt more elaborate structures depending on scale and reproducibility requirements.

## Experiment Logs and Outputs

When using the project-based workflow, finchGE automatically creates a
timestamped directory inside the `logs/` folder for each run.

A typical log directory contains:
- evolved **genotypes** and **phenotypes**
- grammar **derivation trees**
- fitness statistics per generation
- plots (e.g. fitness vs. generation)
- CSV summaries and human-readable reports
- runtime logs for debugging and analysis

This logging system is designed to support **reproducibility**, **analysis**, and
**post-processing** of experimental results.

---

## Where to Go Next

- For hands-on usage examples, see the  [Examples](examples.md) section:
  - Interactive notebook-based examples
  - Project-based experiment examples

- For a deeper explanation of finchGE’s design and core components, see the
  **Core Concepts** section.

That’s all you need to start working with finchGE.
