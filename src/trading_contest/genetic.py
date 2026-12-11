"""Seeded discrete genetic search using the existing optimization contract."""
from dataclasses import dataclass
from random import Random
from types import MappingProxyType

from .optimization import (
    Evaluator, OptimizationResult, Parameter, ReturnDrawdownFitness, SearchSpace,
)

Genome = tuple[Parameter, ...]


@dataclass(frozen=True)
class GeneticConfig:
    seed: int = 4219
    population_size: int = 12
    generations: int = 10
    tournament_size: int = 3
    mutation_rate: float = 0.20
    max_evaluations: int = 60

    def __post_init__(self):
        if not (self.population_size >= 2 and self.generations >= 1
                and 2 <= self.tournament_size <= self.population_size
                and 0 <= self.mutation_rate <= 1 and self.max_evaluations >= 1):
            raise ValueError("invalid genetic search settings")


class GeneticSearch:
    def __init__(
        self, config: GeneticConfig = GeneticConfig(),
        fitness: ReturnDrawdownFitness = ReturnDrawdownFitness(),
    ):
        self.config = config
        self.fitness = fitness

    def optimize(self, ranges: SearchSpace, evaluate: Evaluator) -> OptimizationResult:
        c = self.config
        rng = Random(c.seed)
        names = sorted(ranges)
        domains = [tuple(dict.fromkeys(ranges[name])) for name in names]
        if any(not domain for domain in domains):
            raise ValueError("parameter ranges must be nonempty")
        population = [tuple(rng.choice(domain) for domain in domains)
                      for _ in range(c.population_size)]
        scores = {}
        best = None

        def select() -> Genome:
            return max(rng.sample(population, c.tournament_size),
                       key=scores.__getitem__)

        for generation in range(c.generations):
            for genome in population:
                if genome in scores:
                    continue
                if len(scores) == c.max_evaluations:
                    break
                parameters = MappingProxyType(dict(zip(names, genome)))
                train, validation = evaluate(parameters)
                score = self.fitness(train, validation)
                scores[genome] = score
                if best is None or score > best[1]:
                    best = (genome, score, parameters, train, validation)
            if len(scores) == c.max_evaluations or generation + 1 == c.generations:
                break
            children = [best[0]]
            while len(children) < c.population_size:
                a, b = select(), select()
                child = tuple(
                    rng.choice(domain) if rng.random() < c.mutation_rate
                    else rng.choice((a[i], b[i]))
                    for i, domain in enumerate(domains)
                )
                children.append(child)
            population = children

        _, score, parameters, train, validation = best
        return OptimizationResult(parameters, score, train, validation, len(scores))
