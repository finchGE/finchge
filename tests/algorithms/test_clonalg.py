import pytest

from finchge.algorithm.clonalg import CLONALG


class _FakeInitialiser:
    """Returns fresh unevaluated individuals and remembers them."""

    def __init__(self):
        self.created = []

    def initialise(self):
        from finchge.core.individual import Individual

        ind = Individual.from_genotype([99])
        ind.phenotype = "new"
        self.created.append(ind)
        return ind


def _population(size):
    from finchge.core.individual import Individual
    from finchge.core.population import Population

    individuals = [Individual.from_genotype([i]) for i in range(size)]
    for i, ind in enumerate(individuals):
        ind.phenotype = "x"
        ind.fitness = [float(i)]  # minimising: index 0 is best
    return Population.from_individuals(individuals, population_size=size)


def test_num_random_negative_raises():
    with pytest.raises(ValueError, match="num_random"):
        _make_algorithm(num_random=-1)


def test_num_random_defaults_to_ten_percent():
    algo = _make_algorithm(num_random=None)
    assert algo._resolve_num_random(80) == 8
    assert algo._resolve_num_random(5) == 1  # at least one


def test_num_random_not_below_population_size_raises():
    algo = _make_algorithm(num_random=10)
    algo.set_initialiser(_FakeInitialiser())
    with pytest.raises(ValueError, match="num_random"):
        algo.evolve_one_generation(_population(10))


def test_missing_initialiser_raises_when_num_random_positive():
    algo = _make_algorithm(num_random=2)
    with pytest.raises(RuntimeError, match="initialiser"):
        algo.evolve_one_generation(_population(10))


def test_num_random_zero_needs_no_initialiser():
    algo = _make_algorithm(num_random=0)
    next_pop = algo.evolve_one_generation(_population(10))
    assert len(next_pop.individuals) == 10


def test_newcomers_replace_the_worst():
    algo = _make_algorithm(num_select=2, num_clones=2, num_random=3)
    initialiser = _FakeInitialiser()
    algo.set_initialiser(initialiser)
    pop = _population(10)
    worst_three = pop.individuals[-3:]

    next_pop = algo.evolve_one_generation(pop)

    assert len(next_pop.individuals) == 10
    assert len(initialiser.created) == 3
    for newcomer in initialiser.created:
        assert newcomer in next_pop.individuals
        assert newcomer.fitness is not None  # evaluated with the clones
    for old in worst_three:
        assert old not in next_pop.individuals


def test_non_selected_individuals_do_not_stay_frozen():
    # Regression for H1: before random replacement, the individuals outside
    # the top num_select were carried forward unchanged for the whole run.
    algo = _make_algorithm(num_select=2, num_clones=2, num_random=2)
    algo.set_initialiser(_FakeInitialiser())
    pop = _population(10)
    non_selected = pop.individuals[2:]

    for _ in range(5):
        pop = algo.evolve_one_generation(pop)

    assert any(ind not in pop.individuals for ind in non_selected)


class _FakeEval:
    def get_maximize_flags(self):
        return [False]

    def refresh_mapping_all(self, individuals):
        pass

    def evaluate_population(self, population):
        for ind in population.individuals:
            if ind.fitness is None:
                ind.fitness = [0.0]


def _make_algorithm(**kwargs) -> CLONALG:
    from unittest.mock import MagicMock

    from finchge.core.individual import Individual

    mutation = MagicMock()

    def _offspring():
        o = Individual.from_genotype([1])
        o.phenotype = "x"
        o.fitness = [0.0]
        return o

    mutation.mutate.side_effect = lambda ind: _offspring()
    defaults = dict(
        num_select=3,
        num_clones=5,
        hyper_factor=0.5,
        num_random=0,
        mutation=mutation,
        fitness_evaluator=_FakeEval(),
        random_state=42,
    )
    defaults.update(kwargs)
    return CLONALG(**defaults)


def test_num_select_zero_raises():
    with pytest.raises(ValueError, match="num_select"):
        _make_algorithm(num_select=0)


def test_num_clones_zero_raises():
    with pytest.raises(ValueError, match="num_clones"):
        _make_algorithm(num_clones=0)


def test_hyper_factor_zero_raises():
    with pytest.raises(ValueError, match="hyper_factor"):
        _make_algorithm(hyper_factor=0.0)


def test_hyper_factor_negative_raises():
    with pytest.raises(ValueError, match="hyper_factor"):
        _make_algorithm(hyper_factor=-1.0)


def test_max_best_set_from_evaluator():
    algo = _make_algorithm()
    assert algo.max_best is False


def test_next_generation_has_correct_size():
    from finchge.core.individual import Individual
    from finchge.core.population import Population

    algo = _make_algorithm(num_select=3, num_clones=4)
    pop_size = 10
    individuals = [Individual.from_genotype([i]) for i in range(pop_size)]
    for i, ind in enumerate(individuals):
        ind.phenotype = "x"
        ind.fitness = [float(i)]
    pop = Population.from_individuals(individuals, population_size=pop_size)
    next_pop = algo.evolve_one_generation(pop)
    assert len(next_pop.individuals) == pop_size
