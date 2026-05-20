
"""
nsga3_2opt.py

NSGA-III simplificado com 2-opt para VRP verde de um único veículo.

Esta versão foi ajustada para que os parâmetros sejam passados explicitamente por quem usa o algoritmo:

1. Parâmetros multiobjetivo:
   - distância
   - tempo
   - pedágio
   - combustível
   - CO2
   - risco
   - janela de tempo

2. Parâmetros do algoritmo genético:
   - tamanho da população
   - número de gerações
   - probabilidade de crossover
   - probabilidade de mutação
   - frequência do 2-opt
   - número de passadas do 2-opt
   - timeout
   - seed

Uso recomendado:

from nsga3_2opt import (
    Edge,
    Stop,
    Instance,
    MultiObjectiveParams,
    GeneticParams,
    nsga3_2opt_project,
)

objective_params = MultiObjectiveParams(
    distancia=1.0,
    tempo=0.5,
    pedagio=1.0,
    combustivel=8.0,
    co2=15.0,
    risco=2.0,
    janela=3.0,
)

genetic_params = GeneticParams(
    pop_size=60,
    generations=80,
    crossover_prob=0.7,
    mutation_prob=0.1,
    two_opt_every=10,
    two_opt_passes=1,
    timeout_s=20.0,
    seed=123,
)

status, order, result, operations, elapsed, pareto = nsga3_2opt_project(
    instance=instance,
    objective_params=objective_params,
    genetic_params=genetic_params,
)

Compatibilidade:
A função antiga nsga3_2opt(...) continua funcionando com o parâmetro weights.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union


Individual = List[int]
Route = List[int]


@dataclass
class Edge:
    distance_km: float
    time_min: float
    toll: float
    fuel_l: float
    co2_kg: float
    risk: float


@dataclass
class Stop:
    idx: int
    cep: str
    demand: int
    service_time_min: float
    tw_start_min: float
    tw_end_min: float


@dataclass
class Instance:
    stops: List[Stop]          # índice 0 = origem
    edges: List[List[Edge]]    # matriz de deslocamentos
    capacity: int = 999999     # não usado quando single_vehicle=True


@dataclass
class MultiObjectiveParams:
    """
    Pesos/condições do problema multiobjetivo.

    Aumentar um peso faz o algoritmo priorizar mais aquele critério.
    """
    distancia: float = 1.0
    tempo: float = 0.5
    pedagio: float = 1.0
    combustivel: float = 8.0
    co2: float = 15.0
    risco: float = 2.0
    janela: float = 3.0
    fixed_vehicle_cost: float = 20.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "distancia": self.distancia,
            "tempo": self.tempo,
            "pedagio": self.pedagio,
            "combustivel": self.combustivel,
            "co2": self.co2,
            "risco": self.risco,
            "janela": self.janela,
            "fixed_vehicle_cost": self.fixed_vehicle_cost,
        }


@dataclass
class GeneticParams:
    """
    Parâmetros do algoritmo genético.
    """
    pop_size: int = 60
    generations: int = 80
    crossover_prob: float = 0.7
    mutation_prob: float = 0.1
    two_opt_every: int = 10
    two_opt_passes: int = 1
    timeout_s: float = 20.0
    seed: Optional[int] = None


@dataclass
class EvalResult:
    objective_cost: float
    objective_co2: float
    objective_window: float
    scalar: float
    distance_km: float
    time_min: float
    toll: float
    fuel_l: float
    co2_kg: float
    risk: float
    window_penalty: float
    vehicles: int
    routes: List[Route]


def normalize_objective_params(params: Optional[Union[Dict[str, float], MultiObjectiveParams]]) -> Dict[str, float]:
    """
    Aceita tanto dict quanto MultiObjectiveParams.
    """
    if params is None:
        return MultiObjectiveParams().as_dict()

    if isinstance(params, MultiObjectiveParams):
        return params.as_dict()

    normalized = MultiObjectiveParams().as_dict()
    normalized.update(params)
    return normalized


def split_single_vehicle(order: Individual) -> List[Route]:
    """
    Força uso de apenas um veículo.
    A volta para a origem é calculada em evaluate().
    """
    return [order]


def evaluate(
    order: Individual,
    instance: Instance,
    weights: Optional[Union[Dict[str, float], MultiObjectiveParams]] = None,
) -> EvalResult:
    """
    Avalia uma rota do VRP verde.

    A rota sempre:
    - começa na origem 0;
    - visita todos os clientes na ordem informada;
    - retorna para a origem 0.

    Os pesos multiobjetivo podem ser passados como dict ou MultiObjectiveParams.
    """
    w = normalize_objective_params(weights)
    routes = split_single_vehicle(order)

    fixed_vehicle_cost = w.get("fixed_vehicle_cost", 20.0)

    total_distance = 0.0
    total_time = 0.0
    total_toll = 0.0
    total_fuel = 0.0
    total_co2 = 0.0
    total_risk = 0.0
    window_penalty = 0.0

    for route in routes:
        current_time = 0.0
        previous = 0

        for customer in route:
            edge = instance.edges[previous][customer]
            stop = instance.stops[customer]

            arrival = current_time + edge.time_min

            if arrival < stop.tw_start_min:
                penalty = stop.tw_start_min - arrival
                current_time = stop.tw_start_min
            elif arrival > stop.tw_end_min:
                penalty = 2.0 * (arrival - stop.tw_end_min)
                current_time = arrival
            else:
                penalty = 0.0
                current_time = arrival

            current_time += stop.service_time_min

            total_distance += edge.distance_km
            total_time += edge.time_min
            total_toll += edge.toll
            total_fuel += edge.fuel_l
            total_co2 += edge.co2_kg
            total_risk += edge.risk
            window_penalty += penalty

            previous = customer

        # retorno obrigatório para origem
        edge = instance.edges[previous][0]
        total_distance += edge.distance_km
        total_time += edge.time_min
        total_toll += edge.toll
        total_fuel += edge.fuel_l
        total_co2 += edge.co2_kg
        total_risk += edge.risk

    objective_cost = (
        fixed_vehicle_cost * len(routes)
        + w.get("distancia", 1.0) * total_distance
        + w.get("tempo", 0.5) * total_time
        + w.get("pedagio", 1.0) * total_toll
        + w.get("combustivel", 8.0) * total_fuel
        + w.get("risco", 2.0) * total_risk
        + w.get("janela", 3.0) * window_penalty
    )

    objective_co2 = total_co2
    objective_window = window_penalty

    # Escalarização usada apenas para escolher uma solução final única.
    # A ordenação não dominada continua considerando:
    # objective_cost, objective_co2 e objective_window.
    scalar = objective_cost + w.get("co2", 15.0) * objective_co2

    return EvalResult(
        objective_cost=objective_cost,
        objective_co2=objective_co2,
        objective_window=objective_window,
        scalar=scalar,
        distance_km=total_distance,
        time_min=total_time,
        toll=total_toll,
        fuel_l=total_fuel,
        co2_kg=total_co2,
        risk=total_risk,
        window_penalty=window_penalty,
        vehicles=len(routes),
        routes=routes,
    )


def dominates(a: EvalResult, b: EvalResult) -> bool:
    a_values = (a.objective_cost, a.objective_co2, a.objective_window)
    b_values = (b.objective_cost, b.objective_co2, b.objective_window)

    return all(x <= y for x, y in zip(a_values, b_values)) and any(x < y for x, y in zip(a_values, b_values))


def non_dominated_sort(population: List[Individual], evaluations: Dict[Tuple[int, ...], EvalResult]) -> List[List[Individual]]:
    population = [ind for ind in population if tuple(ind) in evaluations]

    if not population:
        return []

    domination_sets = {}
    dominated_count = {}
    fronts: List[List[Individual]] = [[]]

    for p in population:
        tp = tuple(p)
        domination_sets[tp] = []
        dominated_count[tp] = 0

        for q in population:
            if p == q:
                continue

            tq = tuple(q)

            if dominates(evaluations[tp], evaluations[tq]):
                domination_sets[tp].append(q)
            elif dominates(evaluations[tq], evaluations[tp]):
                dominated_count[tp] += 1

        if dominated_count[tp] == 0:
            fronts[0].append(p)

    i = 0

    while i < len(fronts) and fronts[i]:
        next_front = []

        for p in fronts[i]:
            for q in domination_sets[tuple(p)]:
                tq = tuple(q)
                dominated_count[tq] -= 1

                if dominated_count[tq] == 0:
                    next_front.append(q)

        if next_front:
            fronts.append(next_front)

        i += 1

    return fronts


def crowding_distance(front: List[Individual], evaluations: Dict[Tuple[int, ...], EvalResult]) -> Dict[Tuple[int, ...], float]:
    front = [ind for ind in front if tuple(ind) in evaluations]
    distance = {tuple(ind): 0.0 for ind in front}

    if len(front) <= 2:
        for ind in front:
            distance[tuple(ind)] = float("inf")
        return distance

    objectives = [
        lambda ev: ev.objective_cost,
        lambda ev: ev.objective_co2,
        lambda ev: ev.objective_window,
    ]

    for objective in objectives:
        sorted_front = sorted(front, key=lambda ind: objective(evaluations[tuple(ind)]))

        first = tuple(sorted_front[0])
        last = tuple(sorted_front[-1])

        distance[first] = float("inf")
        distance[last] = float("inf")

        min_value = objective(evaluations[first])
        max_value = objective(evaluations[last])

        if math.isclose(min_value, max_value):
            continue

        for i in range(1, len(sorted_front) - 1):
            previous_value = objective(evaluations[tuple(sorted_front[i - 1])])
            next_value = objective(evaluations[tuple(sorted_front[i + 1])])
            distance[tuple(sorted_front[i])] += (next_value - previous_value) / (max_value - min_value)

    return distance


def rank_and_crowding(population: List[Individual], evaluations: Dict[Tuple[int, ...], EvalResult]):
    fronts = non_dominated_sort(population, evaluations)

    rank = {}
    crowding = {}

    for r, front in enumerate(fronts):
        distances = crowding_distance(front, evaluations)

        for ind in front:
            key = tuple(ind)
            rank[key] = r
            crowding[key] = distances[key]

    return rank, crowding, fronts


def tournament(population: List[Individual], rank, crowding) -> Individual:
    valid = [ind for ind in population if tuple(ind) in rank and tuple(ind) in crowding]

    if len(valid) < 2:
        return random.choice(population)[:]

    a, b = random.sample(valid, 2)
    ta, tb = tuple(a), tuple(b)

    if rank[ta] < rank[tb]:
        return a[:]

    if rank[tb] < rank[ta]:
        return b[:]

    return a[:] if crowding[ta] >= crowding[tb] else b[:]


def order_crossover(parent_1: Individual, parent_2: Individual) -> Individual:
    n = len(parent_1)

    if n < 2:
        return parent_1[:]

    a, b = sorted(random.sample(range(n), 2))

    child = [-1] * n
    child[a:b + 1] = parent_1[a:b + 1]

    fill = [x for x in parent_2 if x not in child]
    k = 0

    for i in range(n):
        if child[i] == -1:
            child[i] = fill[k]
            k += 1

    return child


def mutate(individual: Individual, mutation_prob: float) -> Individual:
    child = individual[:]

    if len(child) < 2:
        return child

    if random.random() < mutation_prob:
        if random.random() < 0.5:
            i, j = sorted(random.sample(range(len(child)), 2))
            child[i:j + 1] = reversed(child[i:j + 1])
        else:
            i, j = random.sample(range(len(child)), 2)
            child[i], child[j] = child[j], child[i]

    return child


def two_opt(
    order: Individual,
    instance: Instance,
    weights: Optional[Union[Dict[str, float], MultiObjectiveParams]] = None,
    passes: int = 1,
) -> Individual:
    best = order[:]
    best_value = evaluate(best, instance, weights).scalar
    n = len(best)

    for _ in range(passes):
        improved = False

        for i in range(n - 1):
            for j in range(i + 1, n):
                candidate = best[:]
                candidate[i:j + 1] = reversed(candidate[i:j + 1])

                value = evaluate(candidate, instance, weights).scalar

                if value < best_value:
                    best = candidate
                    best_value = value
                    improved = True

        if not improved:
            break

    return best


def initialize_population(n_customers: int, pop_size: int) -> List[Individual]:
    base = list(range(1, n_customers + 1))
    population = []

    for _ in range(pop_size):
        individual = base[:]
        random.shuffle(individual)
        population.append(individual)

    return population


def nsga3_2opt(
    instance: Instance,
    weights: Optional[Union[Dict[str, float], MultiObjectiveParams]] = None,
    pop_size: int = 60,
    generations: int = 80,
    crossover_prob: float = 0.7,
    mutation_prob: float = 0.1,
    two_opt_every: int = 10,
    two_opt_passes: int = 1,
    timeout_s: float = 20.0,
    seed: Optional[int] = None,
):
    """
    Executa NSGA-III simplificado com 2-opt.

    Compatível com o uso anterior:
        nsga3_2opt(instance, weights, pop_size, generations, ...)

    Retorna:
        status, best_order, best_eval, operations, elapsed, pareto_evaluations
    """
    objective_params = normalize_objective_params(weights)

    return _run_nsga3_2opt(
        instance=instance,
        objective_params=objective_params,
        genetic_params=GeneticParams(
            pop_size=pop_size,
            generations=generations,
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
            two_opt_every=two_opt_every,
            two_opt_passes=two_opt_passes,
            timeout_s=timeout_s,
            seed=seed,
        ),
    )


def nsga3_2opt_project(
    instance: Instance,
    objective_params: Optional[Union[Dict[str, float], MultiObjectiveParams]] = None,
    genetic_params: Optional[GeneticParams] = None,
):
    """
    Função principal recomendada para o projeto.

    Recebe explicitamente:
    - objective_params: condições/pesos multiobjetivo.
    - genetic_params: parâmetros do algoritmo genético.

    Exemplo:
        nsga3_2opt_project(
            instance,
            objective_params=MultiObjectiveParams(co2=30, janela=10),
            genetic_params=GeneticParams(pop_size=100, generations=200)
        )
    """
    if genetic_params is None:
        genetic_params = GeneticParams()

    return _run_nsga3_2opt(
        instance=instance,
        objective_params=normalize_objective_params(objective_params),
        genetic_params=genetic_params,
    )


def _run_nsga3_2opt(
    instance: Instance,
    objective_params: Dict[str, float],
    genetic_params: GeneticParams,
):
    if genetic_params.seed is not None:
        random.seed(genetic_params.seed)

    start = time.perf_counter()
    deadline = start + genetic_params.timeout_s

    n_customers = len(instance.stops) - 1
    population = initialize_population(n_customers, genetic_params.pop_size)

    evaluations: Dict[Tuple[int, ...], EvalResult] = {}
    operations = 0

    for individual in population:
        evaluations[tuple(individual)] = evaluate(individual, instance, objective_params)
        operations += 1

    for generation in range(genetic_params.generations):
        if time.perf_counter() >= deadline:
            best = min(evaluations.items(), key=lambda item: item[1].scalar)
            return "TIMEOUT", list(best[0]), best[1], operations, time.perf_counter() - start, list(evaluations.values())

        rank, crowding, _ = rank_and_crowding(population, evaluations)

        offspring = []

        while len(offspring) < genetic_params.pop_size:
            parent_1 = tournament(population, rank, crowding)
            parent_2 = tournament(population, rank, crowding)

            if random.random() < genetic_params.crossover_prob:
                child = order_crossover(parent_1, parent_2)
            else:
                child = parent_1[:]

            child = mutate(child, genetic_params.mutation_prob)

            if genetic_params.two_opt_every > 0 and generation % genetic_params.two_opt_every == 0:
                child = two_opt(child, instance, objective_params, passes=genetic_params.two_opt_passes)

            offspring.append(child)
            operations += 1

            if time.perf_counter() >= deadline:
                break

        combined = population + offspring

        for individual in combined:
            if time.perf_counter() >= deadline:
                break

            key = tuple(individual)

            if key not in evaluations:
                evaluations[key] = evaluate(individual, instance, objective_params)
                operations += 1

        combined = [individual for individual in combined if tuple(individual) in evaluations]
        _, _, fronts = rank_and_crowding(combined, evaluations)

        new_population = []

        for front in fronts:
            if len(new_population) + len(front) <= genetic_params.pop_size:
                new_population.extend(front)
            else:
                distances = crowding_distance(front, evaluations)
                sorted_front = sorted(front, key=lambda individual: distances[tuple(individual)], reverse=True)
                new_population.extend(sorted_front[: genetic_params.pop_size - len(new_population)])
                break

        if new_population:
            population = new_population

    best = min(evaluations.items(), key=lambda item: item[1].scalar)

    return "OK", list(best[0]), best[1], operations, time.perf_counter() - start, list(evaluations.values())
