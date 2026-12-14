from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from finchge.core.individual import Individual
from finchge.core.population import Population
from finchge.grammar.derivation_tree import TreeNode
from finchge.operators.base import GECrossoverStrategy, GEMutationStrategy
from finchge.utils.random_mixin import RandomStateMixin

# nodes-per-genome-codon ratio for these grammars, measured empirically, used
# to size the tree-based bloat gate off the existing genome_length config
# value without needing a genome/genotype at all
NODES_PER_CODON = 2.4


class BaseAlgorithm(RandomStateMixin, ABC):
    """Abstract base class for Search Algorithm"""

    def __init__(self, random_state: Optional[Any] = None) -> None:
        super().__init__(random_state=random_state)

    def reset(self) -> None:
        """Clear any state kept between generations.

        Called by GrammaticalEvolution at the start of every run (not when
        resuming from a checkpoint). Stateless algorithms need not override it.
        """

    @abstractmethod
    def sort_population(self, population: Population) -> None:
        ...

    @abstractmethod
    def evolve_one_generation(self, population: Population) -> Population:
        ...

    def apply_crossover(
        self,
        crossover_strategy: GECrossoverStrategy,
        selected_individuals: list[Individual],
        new_pop_size: int,
    ) -> list[Individual]:
        offsprings: list[Individual] = []
        # create offsprings (population.population_size : total required population)
        while len(offsprings) < new_pop_size:
            i = self.rng.randrange(len(selected_individuals))
            j = self.rng.randrange(len(selected_individuals))

            offspring1, offspring2 = crossover_strategy.cross(
                selected_individuals[i],
                selected_individuals[j],
            )
            # offspring 1 is first added, second is added only if the population size is not met
            # just to avoid extra  individual
            # which would be removed during replacement but may affect benchmarking comparisons
            offsprings.append(offspring1)
            if len(offsprings) < new_pop_size:
                offsprings.append(offspring2)
        return offsprings

    def apply_mutation(
        self, mutation_strategy: GEMutationStrategy, individuals: list[Individual]
    ) -> Population:
        max_genome_length = getattr(
            self.fitness_evaluator, "_configured_genome_length", None
        )
        max_tree_nodes = (
            max_genome_length * NODES_PER_CODON if max_genome_length else None
        )
        mutated_offsprings: list[Individual] = []
        for ind in individuals:
            mutant = mutation_strategy.mutate(ind)
            if max_tree_nodes and mutant.tree is not None:
                # reject and retry gate limiting by tree node count to avoid bloat
                for _ in range(50):
                    node_count = TreeNode.count_nodes_in_string(mutant.tree)
                    if node_count <= max_tree_nodes:
                        break
                    mutant = mutation_strategy.mutate(ind)
            mutated_offsprings.append(mutant)

        # Create new population from offspring
        offspring_population = Population.from_individuals(
            individuals=mutated_offsprings,
            population_size=len(individuals),
        )
        return offspring_population

    def _is_mapping_valid(self, ind: Individual) -> bool:
        return not ind.invalid

    def _has_usable_fitness(self, ind: Individual) -> bool:
        return bool(ind.fitness) and all(np.isfinite(v) for v in ind.fitness)

    def _is_selectable(self, ind: Individual) -> bool:
        return self._is_mapping_valid(ind) and self._has_usable_fitness(ind)

    def _get_selectable_individuals(self, population: Population) -> list[Individual]:
        return [ind for ind in population.individuals if self._is_selectable(ind)]

    def _get_operators(self) -> list[Any]:
        return []

    def inject_operator_rng(self) -> None:
        np_rng = getattr(self, "_np_rng", None)
        for op in self._get_operators():
            if hasattr(
                op, "inject_rng"
            ):  # Multiple operator needs to inject rng to individual mutations
                op.inject_rng(self._rng, np_rng)
            else:
                if hasattr(op, "_rng"):
                    op._rng = self._rng
                if np_rng is not None and hasattr(op, "_np_rng"):
                    op._np_rng = np_rng


class BaseAlgorithmSO(BaseAlgorithm):
    """Base class for single-objective algorithms.
    Provides default sort_population and get_best_individual
    using self.max_best, which subclasses must set in __init__."""

    max_best: bool  # must be set by subclass

    def sort_population(self, population: Population) -> None:
        population.individuals[:] = Individual.rank(
            population.individuals, self.max_best
        )

    def get_best_individual(self, population: Population) -> Individual:
        valid = [ind for ind in population.individuals if ind.has_usable_fitness()]
        if not valid:
            raise ValueError("No evaluated individuals in population.")
        return (
            max(valid, key=lambda ind: ind.fitness[0])
            if self.max_best
            else min(valid, key=lambda ind: ind.fitness[0])
        )


class BaseAlgorithmMO(BaseAlgorithm):
    """
    Base class for multi-objective algorithms.
    Enforces get_pareto_front. All multi-objective algorithms inherit BaseAlgorithmMO
    and must implement get_pareto_front
    """

    @abstractmethod
    def get_pareto_front(self, population: Population) -> list[Individual]:
        ...
