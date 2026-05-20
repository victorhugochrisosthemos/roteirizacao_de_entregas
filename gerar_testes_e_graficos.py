
"""
gerar_graficos_apresentacao.py

Coloque este arquivo na MESMA pasta que:
    - nsga3_2opt.py
    - backtracking.py

Objetivo:
Gerar testes e gráficos para usar no PPT de apresentação do projeto.

O que este teste mostra:
1. Eficiência computacional:
   - tempo de execução por número de clientes;
   - operações aproximadas por número de clientes;
   - ponto onde o backtracking deixa de ser viável.

2. Qualidade da heurística:
   - gap percentual do NSGA-III + 2-opt em relação ao backtracking,
     somente nas instâncias em que o backtracking termina.

3. Sensibilidade multiobjetivo:
   - como a rota e as métricas do NSGA mudam quando o peso de distância,
     tempo, pedágio, combustível, CO2, risco e janela de tempo é alterado.

Saídas:
    resultados_ppt/resultados_eficiencia.csv
    resultados_ppt/resultados_multiobjetivo.csv
    resultados_ppt/grafico_01_tempo_execucao.png
    resultados_ppt/grafico_02_operacoes.png
    resultados_ppt/grafico_03_status_backtracking.png
    resultados_ppt/grafico_04_gap_nsga_backtracking.png
    resultados_ppt/grafico_05_sensibilidade_multiobjetivo.png
    resultados_ppt/grafico_06_rotas_nsga_por_cenario.png
    resultados_ppt/grafico_07_metricas_absolutas_por_cenario.png

Execução:
    python gerar_graficos_apresentacao.py

Dependências:
    pip install pandas matplotlib numpy
"""

from __future__ import annotations

import importlib
import itertools
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. Importação dos algoritmos do projeto
# ============================================================

def import_project_modules():
    current_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(current_dir))

    nsga_module = importlib.import_module("nsga3_2opt")
    bt_module = importlib.import_module("backtracking")

    return nsga_module, bt_module


NSGA_MODULE, BT_MODULE = import_project_modules()


def get_function(module, candidates: List[str]):
    for name in candidates:
        if hasattr(module, name):
            return getattr(module, name)

    raise AttributeError(f"Não encontrei nenhuma função {candidates} em {module.__name__}")


NSGA_FUNC = get_function(
    NSGA_MODULE,
    ["nsga3_2opt_project", "nsga3_2opt", "insga3_2opt"],
)

BT_FUNC = get_function(
    BT_MODULE,
    ["backtracking_exact", "backtracking"],
)


NSGA_Stop = getattr(NSGA_MODULE, "Stop")
NSGA_Edge = getattr(NSGA_MODULE, "Edge")
NSGA_Instance = getattr(NSGA_MODULE, "Instance")

BT_Stop = getattr(BT_MODULE, "Stop")
BT_Edge = getattr(BT_MODULE, "Edge")
BT_Instance = getattr(BT_MODULE, "Instance")


# Dataclasses novas do NSGA, caso existam na versão modificada.
NSGA_MultiObjectiveParams = getattr(NSGA_MODULE, "MultiObjectiveParams", None)
NSGA_GeneticParams = getattr(NSGA_MODULE, "GeneticParams", None)


# ============================================================
# 2. Cenários multiobjetivo para apresentação
# ============================================================

SCENARIOS: Dict[str, Dict[str, float]] = {
    "Equilibrado": {
        "distancia": 1.0,
        "tempo": 0.5,
        "pedagio": 1.0,
        "combustivel": 8.0,
        "co2": 15.0,
        "risco": 2.0,
        "janela": 3.0,
    },
    "Menor distância": {
        "distancia": 12.0,
        "tempo": 0.2,
        "pedagio": 0.1,
        "combustivel": 0.5,
        "co2": 0.5,
        "risco": 0.2,
        "janela": 0.2,
    },
    "Menor tempo": {
        "distancia": 0.2,
        "tempo": 12.0,
        "pedagio": 0.1,
        "combustivel": 0.5,
        "co2": 0.5,
        "risco": 0.2,
        "janela": 0.2,
    },
    "Menor pedágio": {
        "distancia": 0.2,
        "tempo": 0.2,
        "pedagio": 20.0,
        "combustivel": 0.5,
        "co2": 0.5,
        "risco": 0.2,
        "janela": 0.2,
    },
    "Menor combustível": {
        "distancia": 0.2,
        "tempo": 0.2,
        "pedagio": 0.1,
        "combustivel": 20.0,
        "co2": 0.5,
        "risco": 0.2,
        "janela": 0.2,
    },
    "Menor CO2": {
        "distancia": 0.2,
        "tempo": 0.2,
        "pedagio": 0.1,
        "combustivel": 0.5,
        "co2": 35.0,
        "risco": 0.2,
        "janela": 0.2,
    },
    "Menor risco": {
        "distancia": 0.2,
        "tempo": 0.2,
        "pedagio": 0.1,
        "combustivel": 0.5,
        "co2": 0.5,
        "risco": 25.0,
        "janela": 0.2,
    },
    "Melhor janela": {
        "distancia": 0.2,
        "tempo": 0.2,
        "pedagio": 0.1,
        "combustivel": 0.5,
        "co2": 0.5,
        "risco": 0.2,
        "janela": 35.0,
    },
}


# ============================================================
# 3. Instâncias sintéticas controladas
# ============================================================

def generate_raw_instance(n_clients: int, seed: int) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, float]]]]:
    """
    Gera uma instância sintética controlada.

    A instância é propositalmente construída com trade-offs:
    - vias rápidas têm pedágio;
    - rotas curtas podem ter risco maior;
    - rotas lentas consomem mais combustível;
    - janelas de tempo favorecem outra ordem de visita.
    """
    random.seed(seed)

    stops: List[Dict[str, Any]] = []

    stops.append(
        {
            "idx": 0,
            "cep": "ORIGEM",
            "x": 50.0,
            "y": 50.0,
            "demand": 0,
            "service_time_min": 0.0,
            "tw_start_min": 0.0,
            "tw_end_min": 9999.0,
        }
    )

    for i in range(1, n_clients + 1):
        angle = 2 * math.pi * (i / max(n_clients, 1))
        radius = random.uniform(20, 48)

        # Distribui em torno da origem, mas com ruído.
        x = 50 + radius * math.cos(angle) + random.uniform(-8, 8)
        y = 50 + radius * math.sin(angle) + random.uniform(-8, 8)

        # Janelas alternadas para criar conflito com a rota puramente espacial.
        if i % 3 == 0:
            tw_start = random.uniform(0, 90)
        elif i % 3 == 1:
            tw_start = random.uniform(80, 180)
        else:
            tw_start = random.uniform(160, 280)

        tw_width = random.uniform(70, 150)

        stops.append(
            {
                "idx": i,
                "cep": f"CEP_{i:03d}",
                "x": x,
                "y": y,
                "demand": random.randint(1, 10),
                "service_time_min": random.uniform(5, 15),
                "tw_start_min": tw_start,
                "tw_end_min": tw_start + tw_width,
            }
        )

    n = len(stops)
    edges: List[List[Dict[str, float]]] = [[{} for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                edges[i][j] = {
                    "distance_km": 0.0,
                    "time_min": 0.0,
                    "toll": 0.0,
                    "fuel_l": 0.0,
                    "co2_kg": 0.0,
                    "risk": 0.0,
                }
                continue

            a = stops[i]
            b = stops[j]
            straight = math.hypot(a["x"] - b["x"], a["y"] - b["y"])

            # Distância urbana simulada.
            distance_km = straight * random.uniform(1.08, 1.38)

            # Corredores rápidos: mais tempo eficiente, mas com pedágio.
            fast_corridor = (i + j) % 4 == 0 or distance_km > 45
            if fast_corridor:
                speed = random.choice([55, 65, 75])
                toll = 5.0 + 0.22 * distance_km
            else:
                speed = random.choice([25, 30, 35, 40])
                toll = 0.0

            # Risco maior em certos destinos.
            risky_destination = j % 4 == 0 or j % 5 == 0
            risk = 1.0 + (5.0 if risky_destination else 1.2) + random.uniform(0.0, 2.0)

            # Congestionamento: aumenta tempo, combustível e CO2.
            center_distance = math.hypot(b["x"] - 50.0, b["y"] - 50.0)
            congestion = 1.0 + max(0.0, 35.0 - center_distance) / 95.0

            time_min = (distance_km / speed) * 60.0 * congestion
            fuel_l = distance_km * 0.095 * congestion
            co2_kg = fuel_l * 2.31 * congestion

            edges[i][j] = {
                "distance_km": distance_km,
                "time_min": time_min,
                "toll": toll,
                "fuel_l": fuel_l,
                "co2_kg": co2_kg,
                "risk": risk,
            }

    return stops, edges


def convert_instance(raw_stops, raw_edges, StopClass, EdgeClass, InstanceClass):
    stops = [
        StopClass(
            idx=s["idx"],
            cep=s["cep"],
            demand=s["demand"],
            service_time_min=s["service_time_min"],
            tw_start_min=s["tw_start_min"],
            tw_end_min=s["tw_end_min"],
        )
        for s in raw_stops
    ]

    edges = []
    for row in raw_edges:
        edge_row = []
        for e in row:
            edge_row.append(
                EdgeClass(
                    distance_km=e["distance_km"],
                    time_min=e["time_min"],
                    toll=e["toll"],
                    fuel_l=e["fuel_l"],
                    co2_kg=e["co2_kg"],
                    risk=e["risk"],
                )
            )
        edges.append(edge_row)

    try:
        return InstanceClass(stops=stops, edges=edges, capacity=999999)
    except TypeError:
        return InstanceClass(stops=stops, edges=edges)


def make_instances(n_clients: int, seed: int):
    raw_stops, raw_edges = generate_raw_instance(n_clients, seed)

    nsga_instance = convert_instance(raw_stops, raw_edges, NSGA_Stop, NSGA_Edge, NSGA_Instance)
    bt_instance = convert_instance(raw_stops, raw_edges, BT_Stop, BT_Edge, BT_Instance)

    return raw_stops, raw_edges, nsga_instance, bt_instance


# ============================================================
# 4. Adaptadores de chamada
# ============================================================

def call_nsga(instance, weights: Dict[str, float], n_clients: int, seed: int):
    """
    Chama a versão nova nsga3_2opt_project se existir.
    Caso contrário, usa a assinatura antiga nsga3_2opt.
    """
    pop_size = 60 if n_clients <= 15 else 90
    generations = 80 if n_clients <= 15 else 120

    if NSGA_FUNC.__name__ == "nsga3_2opt_project" and NSGA_MultiObjectiveParams and NSGA_GeneticParams:
        objective_params = NSGA_MultiObjectiveParams(**weights)
        genetic_params = NSGA_GeneticParams(
            pop_size=pop_size,
            generations=generations,
            crossover_prob=0.75,
            mutation_prob=0.15,
            two_opt_every=10,
            two_opt_passes=1,
            timeout_s=20.0,
            seed=seed,
        )

        return NSGA_FUNC(
            instance=instance,
            objective_params=objective_params,
            genetic_params=genetic_params,
        )

    return NSGA_FUNC(
        instance=instance,
        weights=weights,
        pop_size=pop_size,
        generations=generations,
        crossover_prob=0.75,
        mutation_prob=0.15,
        two_opt_every=10,
        two_opt_passes=1,
        timeout_s=20.0,
        seed=seed,
    )


def call_backtracking(instance, weights: Dict[str, float]):
    try:
        return BT_FUNC(
            instance=instance,
            weights=weights,
            timeout_s=5.0,
            max_operations=300000,
        )
    except TypeError:
        return BT_FUNC(
            instance=instance,
            weights=weights,
            timeout_s=5.0,
            max_ops=300000,
        )


def get_attr(obj, names: List[str], default=None):
    if obj is None:
        return default

    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)

    return default


def route_to_text(order: Optional[List[int]]) -> Optional[str]:
    if not order:
        return None
    return " -> ".join(map(str, [0] + order + [0]))


def make_row(
    n: int,
    scenario: str,
    algorithm: str,
    status: str,
    order,
    ev,
    operations,
    elapsed,
):
    return {
        "clientes": n,
        "cenario": scenario,
        "algoritmo": algorithm,
        "status": status,
        "valor_escalar": get_attr(ev, ["scalar"]),
        "distancia_km": get_attr(ev, ["distance_km", "total_distance_km"]),
        "tempo_min": get_attr(ev, ["time_min", "total_time_min"]),
        "pedagio": get_attr(ev, ["toll", "total_toll"]),
        "combustivel_l": get_attr(ev, ["fuel_l", "total_fuel_l"]),
        "co2_kg": get_attr(ev, ["co2_kg", "total_co2_kg"]),
        "risco": get_attr(ev, ["risk", "total_risk"]),
        "janela_penalidade": get_attr(ev, ["window_penalty", "objective_window", "objective_time_window"]),
        "veiculos": get_attr(ev, ["vehicles"]),
        "operacoes": operations,
        "tempo_execucao_s": elapsed,
        "rota": route_to_text(order),
    }


# ============================================================
# 5. Testes para gráficos do PPT
# ============================================================

def run_efficiency_test() -> pd.DataFrame:
    """
    Teste de eficiência:
    Compara tempo e operações à medida que o número de clientes cresce.
    """
    sizes = [5, 6, 7, 8, 9, 10, 12, 15, 20, 30]
    weights = SCENARIOS["Equilibrado"]
    rows = []

    for n in sizes:
        print(f"\n[Eficiência] {n} clientes")
        _, _, nsga_instance, bt_instance = make_instances(n, seed=1000 + n)

        nsga_status, nsga_order, nsga_eval, nsga_ops, nsga_elapsed, *_ = call_nsga(
            instance=nsga_instance,
            weights=weights,
            n_clients=n,
            seed=2000 + n,
        )

        rows.append(
            make_row(
                n=n,
                scenario="Equilibrado",
                algorithm="NSGA-III + 2-opt",
                status=nsga_status,
                order=nsga_order,
                ev=nsga_eval,
                operations=nsga_ops,
                elapsed=nsga_elapsed,
            )
        )

        print(f"  NSGA: {nsga_status}, tempo={nsga_elapsed:.4f}s, ops={nsga_ops}")

        # Backtracking só tenta até 10 clientes.
        # Acima disso, a explosão fatorial já é previsível.
        if n <= 10:
            bt_status, bt_order, bt_eval, bt_ops, bt_elapsed, *_ = call_backtracking(
                instance=bt_instance,
                weights=weights,
            )
        else:
            bt_status, bt_order, bt_eval, bt_ops, bt_elapsed = (
                "Não executado: crescimento fatorial previsto",
                None,
                None,
                None,
                None,
            )

        rows.append(
            make_row(
                n=n,
                scenario="Equilibrado",
                algorithm="Backtracking",
                status=bt_status,
                order=bt_order,
                ev=bt_eval,
                operations=bt_ops,
                elapsed=bt_elapsed,
            )
        )

        print(f"  Backtracking: {bt_status}, tempo={bt_elapsed}, ops={bt_ops}")

    return pd.DataFrame(rows)


def run_multiobjective_test() -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Teste multiobjetivo:
    Usa 9 clientes fixos para mostrar como mudar pesos muda o resultado.
    """
    n = 9
    raw_stops, raw_edges, nsga_instance, bt_instance = make_instances(n, seed=9009)

    rows = []

    for idx, (scenario, weights) in enumerate(SCENARIOS.items()):
        print(f"\n[Multiobjetivo] {scenario}")

        nsga_status, nsga_order, nsga_eval, nsga_ops, nsga_elapsed, *_ = call_nsga(
            instance=nsga_instance,
            weights=weights,
            n_clients=n,
            seed=5000 + idx,
        )

        rows.append(
            make_row(
                n=n,
                scenario=scenario,
                algorithm="NSGA-III + 2-opt",
                status=nsga_status,
                order=nsga_order,
                ev=nsga_eval,
                operations=nsga_ops,
                elapsed=nsga_elapsed,
            )
        )

        print(f"  NSGA: {nsga_status}, valor={get_attr(nsga_eval, ['scalar'])}, rota={route_to_text(nsga_order)}")

        bt_status, bt_order, bt_eval, bt_ops, bt_elapsed, *_ = call_backtracking(
            instance=bt_instance,
            weights=weights,
        )

        rows.append(
            make_row(
                n=n,
                scenario=scenario,
                algorithm="Backtracking",
                status=bt_status,
                order=bt_order,
                ev=bt_eval,
                operations=bt_ops,
                elapsed=bt_elapsed,
            )
        )

        print(f"  Backtracking: {bt_status}, valor={get_attr(bt_eval, ['scalar'])}, rota={route_to_text(bt_order)}")

    return pd.DataFrame(rows), raw_stops


# ============================================================
# 6. Gráficos
# ============================================================

def save_fig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_time(eff: pd.DataFrame, outdir: Path):
    data = eff[eff["tempo_execucao_s"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for alg in ["NSGA-III + 2-opt", "Backtracking"]:
        d = data[data["algoritmo"] == alg].sort_values("clientes")
        ax.plot(d["clientes"], d["tempo_execucao_s"], marker="o", label=alg)

    ax.set_title("Eficiência: tempo de execução")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Tempo (s)")
    ax.grid(True)
    ax.legend()

    save_fig(fig, outdir / "grafico_01_tempo_execucao.png")


def plot_operations(eff: pd.DataFrame, outdir: Path):
    data = eff[eff["operacoes"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for alg in ["NSGA-III + 2-opt", "Backtracking"]:
        d = data[data["algoritmo"] == alg].sort_values("clientes")
        ax.plot(d["clientes"], d["operacoes"], marker="o", label=alg)

    ax.set_title("Eficiência: operações aproximadas")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Operações")
    ax.grid(True)
    ax.legend()

    save_fig(fig, outdir / "grafico_02_operacoes.png")


def plot_backtracking_status(eff: pd.DataFrame, outdir: Path):
    data = eff[eff["algoritmo"] == "Backtracking"].copy()

    status_map = {
        "OK": 2,
        "Crescimento exponencial detectado": 1,
        "Não executado: crescimento fatorial previsto": 0,
    }

    data["status_num"] = data["status"].map(status_map).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(data["clientes"], data["status_num"])
    ax.set_title("Viabilidade do Backtracking")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Status")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["não executado", "interrompido", "OK"])
    ax.grid(axis="y")

    save_fig(fig, outdir / "grafico_03_status_backtracking.png")


def plot_gap(eff: pd.DataFrame, outdir: Path):
    rows = []

    for n, group in eff.groupby("clientes"):
        nsga = group[(group["algoritmo"] == "NSGA-III + 2-opt") & (group["valor_escalar"].notna())]
        bt = group[(group["algoritmo"] == "Backtracking") & (group["status"] == "OK") & (group["valor_escalar"].notna())]

        if nsga.empty or bt.empty:
            continue

        nsga_val = float(nsga.iloc[0]["valor_escalar"])
        bt_val = float(bt.iloc[0]["valor_escalar"])

        if bt_val != 0:
            rows.append(
                {
                    "clientes": n,
                    "gap_percentual": ((nsga_val - bt_val) / bt_val) * 100,
                }
            )

    gap_df = pd.DataFrame(rows)

    if gap_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gap_df["clientes"], gap_df["gap_percentual"], marker="o")
    ax.axhline(0, linestyle="--")
    ax.set_title("Qualidade: gap do NSGA-III em relação ao Backtracking")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Gap (%)")
    ax.grid(True)

    save_fig(fig, outdir / "grafico_04_gap_nsga_backtracking.png")


def plot_multiobjective_sensitivity(multi: pd.DataFrame, outdir: Path):
    nsga = multi[multi["algoritmo"] == "NSGA-III + 2-opt"].copy()

    metrics = [
        "distancia_km",
        "tempo_min",
        "pedagio",
        "combustivel_l",
        "co2_kg",
        "risco",
        "janela_penalidade",
    ]

    normalized = nsga[["cenario"] + metrics].copy()

    for metric in metrics:
        min_v = normalized[metric].min()
        max_v = normalized[metric].max()

        if pd.isna(min_v) or pd.isna(max_v) or math.isclose(float(min_v), float(max_v)):
            normalized[metric] = 0.0
        else:
            normalized[metric] = (normalized[metric] - min_v) / (max_v - min_v)

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(len(metrics))
    width = 0.09

    scenarios = list(SCENARIOS.keys())

    for i, scenario in enumerate(scenarios):
        row = normalized[normalized["cenario"] == scenario]
        if row.empty:
            continue

        values = row[metrics].iloc[0].tolist()
        ax.bar(x + i * width, values, width=width, label=scenario)

    ax.set_title("Sensibilidade multiobjetivo do NSGA-III")
    ax.set_xlabel("Critérios")
    ax.set_ylabel("Valor normalizado")
    ax.set_xticks(x + width * (len(scenarios) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=25)
    ax.legend(fontsize=8)
    ax.grid(axis="y")

    save_fig(fig, outdir / "grafico_05_sensibilidade_multiobjetivo.png")


def parse_route(route_text: str) -> List[int]:
    if not isinstance(route_text, str):
        return []

    return [int(x.strip()) for x in route_text.split("->")]


def plot_routes(multi: pd.DataFrame, raw_stops: List[Dict[str, Any]], outdir: Path):
    nsga = multi[multi["algoritmo"] == "NSGA-III + 2-opt"].copy()

    scenarios = list(SCENARIOS.keys())

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for ax, scenario in zip(axes, scenarios):
        row = nsga[nsga["cenario"] == scenario]
        if row.empty:
            continue

        route = parse_route(row.iloc[0]["rota"])

        xs = [raw_stops[i]["x"] for i in route]
        ys = [raw_stops[i]["y"] for i in route]

        ax.plot(xs, ys, marker="o")
        ax.scatter([raw_stops[0]["x"]], [raw_stops[0]["y"]], s=140)

        for stop in raw_stops:
            label = "O" if stop["idx"] == 0 else str(stop["idx"])
            ax.annotate(label, (stop["x"], stop["y"]), xytext=(4, 4), textcoords="offset points")

        ax.set_title(scenario)
        ax.grid(True)

    fig.suptitle("Mudança das rotas do NSGA-III conforme os pesos multiobjetivo")
    save_fig(fig, outdir / "grafico_06_rotas_nsga_por_cenario.png")


def plot_absolute_metrics(multi: pd.DataFrame, outdir: Path):
    nsga = multi[multi["algoritmo"] == "NSGA-III + 2-opt"].copy()

    metrics = [
        "distancia_km",
        "tempo_min",
        "pedagio",
        "combustivel_l",
        "co2_kg",
        "risco",
        "janela_penalidade",
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):
        ax.bar(nsga["cenario"], nsga[metric])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y")

    axes[-1].axis("off")

    fig.suptitle("Métricas absolutas do NSGA-III por cenário")
    save_fig(fig, outdir / "grafico_07_metricas_absolutas_por_cenario.png")


def generate_graphs(eff: pd.DataFrame, multi: pd.DataFrame, raw_stops: List[Dict[str, Any]], outdir: Path):
    plot_time(eff, outdir)
    plot_operations(eff, outdir)
    plot_backtracking_status(eff, outdir)
    plot_gap(eff, outdir)
    plot_multiobjective_sensitivity(multi, outdir)
    plot_routes(multi, raw_stops, outdir)
    plot_absolute_metrics(multi, outdir)


# ============================================================
# 7. Main
# ============================================================

def main():
    outdir = Path("resultados_ppt")
    outdir.mkdir(exist_ok=True)

    print("Gerando testes para PPT...")
    print(f"NSGA importado: {NSGA_FUNC.__name__}")
    print(f"Backtracking importado: {BT_FUNC.__name__}")

    eff = run_efficiency_test()
    multi, raw_stops = run_multiobjective_test()

    eff.to_csv(outdir / "resultados_eficiencia.csv", index=False, encoding="utf-8-sig")
    multi.to_csv(outdir / "resultados_multiobjetivo.csv", index=False, encoding="utf-8-sig")

    generate_graphs(eff, multi, raw_stops, outdir)

    print("\nArquivos gerados em:", outdir.resolve())
    print("- resultados_eficiencia.csv")
    print("- resultados_multiobjetivo.csv")
    print("- grafico_01_tempo_execucao.png")
    print("- grafico_02_operacoes.png")
    print("- grafico_03_status_backtracking.png")
    print("- grafico_04_gap_nsga_backtracking.png")
    print("- grafico_05_sensibilidade_multiobjetivo.png")
    print("- grafico_06_rotas_nsga_por_cenario.png")
    print("- grafico_07_metricas_absolutas_por_cenario.png")

    print("\nSugestão para o PPT:")
    print("1. Use grafico_01 e grafico_02 para explicar eficiência.")
    print("2. Use grafico_03 para mostrar por que o backtracking não escala.")
    print("3. Use grafico_04 para comparar qualidade quando o ótimo é conhecido.")
    print("4. Use grafico_05, 06 e 07 para mostrar comportamento multiobjetivo do NSGA.")


if __name__ == "__main__":
    main()
