
"""
backtracking_vrp.py

Backtracking exato para VRP/PCV verde de um único veículo.

Características:
- Enumera todas as permutações possíveis dos destinos.
- A primeira parada, índice 0, é a origem.
- A rota sempre retorna à origem no final.
- Interrompe quando detecta crescimento exponencial por timeout ou limite de operações.

Uso básico:

from backtracking_vrp import backtracking_exact

status, order, result, operations, elapsed = backtracking_exact(
    instance=instance,
    weights=weights,
    timeout_s=5,
    max_operations=500000
)
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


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
    capacity: int = 999999     # mantido por compatibilidade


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


def split_single_vehicle(order: Individual) -> List[Route]:
    """
    Força uso de apenas um veículo.
    A volta para a origem é calculada em evaluate().
    """
    return [order]


def evaluate(order: Individual, instance: Instance, weights: Dict[str, float]) -> EvalResult:
    routes = split_single_vehicle(order)

    fixed_vehicle_cost = 20.0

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
        + weights.get("distancia", 1.0) * total_distance
        + weights.get("tempo", 0.5) * total_time
        + weights.get("pedagio", 1.0) * total_toll
        + weights.get("combustivel", 8.0) * total_fuel
        + weights.get("risco", 2.0) * total_risk
        + weights.get("janela", 3.0) * window_penalty
    )

    objective_co2 = total_co2
    objective_window = window_penalty

    scalar = objective_cost + weights.get("co2", 15.0) * objective_co2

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


def backtracking_exact(
    instance: Instance,
    weights: Dict[str, float],
    timeout_s: float = 5.0,
    max_operations: int = 500000,
):
    """
    Executa backtracking exato por enumeração de permutações.

    Retorna:
    status, best_order, best_eval, operations, elapsed

    Status possíveis:
    - "OK"
    - "Crescimento exponencial detectado"
    """
    start = time.perf_counter()

    customers = list(range(1, len(instance.stops)))

    best_order: Optional[Individual] = None
    best_eval: Optional[EvalResult] = None
    operations = 0

    for permutation in itertools.permutations(customers):
        operations += 1

        if operations >= max_operations or time.perf_counter() - start >= timeout_s:
            return (
                "Crescimento exponencial detectado",
                best_order,
                best_eval,
                operations,
                time.perf_counter() - start,
            )

        result = evaluate(list(permutation), instance, weights)

        if best_eval is None or result.scalar < best_eval.scalar:
            best_order = list(permutation)
            best_eval = result

    return "OK", best_order, best_eval, operations, time.perf_counter() - start
