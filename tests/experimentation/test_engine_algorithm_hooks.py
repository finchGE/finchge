from finchge.algorithm.clonalg import CLONALG
from finchge.config import FinchConfig
from finchge.core.engine import GrammaticalEvolution
from finchge.fitness import FitnessEvaluator
from finchge.fitness.fitness_functions import StringMatchFitness
from finchge.grammar import GenotypeMapper, Grammar
from finchge.operators.mutation import IntFlipMutation


def test_engine_gives_initialiser_to_clonalg(tmp_path, monkeypatch):
    # A fresh run (no checkpoint) must hand the engine's initialiser to the
    # algorithm; CLONALG with the default num_random raises without it.
    monkeypatch.chdir(tmp_path)
    config = FinchConfig.from_dict(
        {
            "experiment": {
                "random_seed": 42,
                "num_generations": 3,
                "verbose": False,
            },
            "ge": {
                "population_size": 10,
                "codon_size": 127,
                "genome_length": 20,
                "max_wraps": 0,
                "max_recursion_depth": 10,
                "init_type": "random_genome",
                "mutation_probability": 0.1,
                "crossover_probability": 0.0,
                "elite_size": 0,
            },
        }
    )
    grammar = Grammar(
        """<string> ::= <letter> | <letter><string>
        <letter> ::= a | b | c
        """
    )
    evaluator = FitnessEvaluator(
        fitness_functions=StringMatchFitness("abc"),
        mapper=GenotypeMapper(grammar=grammar, max_recursion_depth=10),
    )
    algorithm = CLONALG(
        num_select=3,
        num_clones=2,
        hyper_factor=0.5,
        mutation=IntFlipMutation(mutation_probability=0.1, codon_size=127),
        fitness_evaluator=evaluator,
    )

    ge = GrammaticalEvolution(
        fitness_evaluator=evaluator,
        grammar=grammar,
        config=config,
        algorithm=algorithm,
        random_state=42,
    )
    result = ge.run()

    assert algorithm._initialiser is ge.initialiser
    assert len(result.population.individuals) == 10
