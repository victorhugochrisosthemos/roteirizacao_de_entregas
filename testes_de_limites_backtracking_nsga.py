
"""
teste_limites_backtracking_nsga.py

Coloque este arquivo na MESMA pasta que:
    - nsga3_2opt.py
    - backtracking.py

Objetivo:
- Testar os limites do Backtracking e do NSGA-III + 2-opt.
- Aumentar progressivamente o número de clientes.
- Parar o Backtracking quando detectar explosão fatorial.
- Continuar testando o NSGA-III em instâncias maiores até timeout/limite configurado.
- Gerar gráficos para apresentação.

Execução:
    python teste_limites_backtracking_nsga.py

Dependências:
    pip install pandas matplotlib numpy

Saídas:
    resultados_limites/resultados_limites.csv
    resultados_limites/grafico_01_tempo_execucao_limites.png
    resultados_limites/grafico_02_operacoes_limites.png
    resultados_limites/grafico_03_status_algoritmos.png
    resultados_limites/grafico_04_custo_por_tamanho.png
    resultados_limites/grafico_05_metricas_nsga_limite.png
"""

from __future__ import annotations

import importlib
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Importa arquivos do projeto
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
    raise AttributeError(f"Nenhuma função {candidates} encontrada em {module.__name__}")


NSGA_FUNC = get_function(NSGA_MODULE, ["nsga3_2opt_project", "nsga3_2opt", "insga3_2opt"])
BT_FUNC = get_function(BT_MODULE, ["backtracking_exact", "backtracking"])

NSGA_Stop = getattr(NSGA_MODULE, "Stop")
NSGA_Edge = getattr(NSGA_MODULE, "Edge")
NSGA_Instance = getattr(NSGA_MODULE, "Instance")

BT_Stop = getattr(BT_MODULE, "Stop")
BT_Edge = getattr(BT_MODULE, "Edge")
BT_Instance = getattr(BT_MODULE, "Instance")

NSGA_MultiObjectiveParams = getattr(NSGA_MODULE, "MultiObjectiveParams", None)
NSGA_GeneticParams = getattr(NSGA_MODULE, "GeneticParams", None)


# ============================================================
# Configurações do teste
# ============================================================

WEIGHTS = {
    "distancia": 1.0,
    "tempo": 0.5,
    "pedagio": 1.0,
    "combustivel": 8.0,
    "co2": 15.0,
    "risco": 2.0,
    "janela": 3.0,
}

# Backtracking: deve quebrar rápido.
BT_TIMEOUT_S = 5.0
BT_MAX_OPERATIONS = 300_000
BT_MAX_N_TO_TRY = 12

# NSGA: continua em instâncias maiores.
NSGA_TIMEOUT_S = 20.0
NSGA_SIZES = [5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 75, 100, 150, 200]

# Ao primeiro timeout do NSGA, os tamanhos seguintes não são executados.
STOP_NSGA_AFTER_TIMEOUT = True


# ============================================================
# Geração de instâncias sintéticas
# ============================================================

def generate_raw_instance(n_clients: int, seed: int) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, float]]]]:
    """
    Instância sintética com trade-offs:
    - rotas rápidas podem ter pedágio;
    - rotas centrais podem ter maior risco;
    - congestionamento afeta tempo, combustível e CO2;
    - janelas de tempo criam penalidades.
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
        angle = 2 * math.pi * i / max(n_clients, 1)
        radius = random.uniform(15, 50)

        x = 50 + radius * math.cos(angle) + random.uniform(-10, 10)
        y = 50 + radius * math.sin(angle) + random.uniform(-10, 10)

        if i % 3 == 0:
            tw_start = random.uniform(0, 90)
        elif i % 3 == 1:
            tw_start = random.uniform(80, 180)
        else:
            tw_start = random.uniform(160, 280)

        tw_width = random.uniform(60, 160)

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
            distance_km = straight * random.uniform(1.08, 1.40)

            fast_corridor = (i + j) % 4 == 0 or distance_km > 45
            if fast_corridor:
                speed = random.choice([55, 65, 75])
                toll = 5.0 + 0.22 * distance_km
            else:
                speed = random.choice([25, 30, 35, 40])
                toll = 0.0

            center_distance = math.hypot(b["x"] - 50, b["y"] - 50)
            congestion = 1.0 + max(0.0, 35.0 - center_distance) / 95.0

            time_min = (distance_km / speed) * 60.0 * congestion
            fuel_l = distance_km * 0.095 * congestion
            co2_kg = fuel_l * 2.31 * congestion

            risky_destination = j % 4 == 0 or j % 5 == 0
            risk = 1.0 + (5.0 if risky_destination else 1.2) + random.uniform(0, 2.0)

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

    return nsga_instance, bt_instance


# ============================================================
# Chamadas compatíveis com versões diferentes dos arquivos
# ============================================================

def call_nsga(instance, n_clients: int, seed: int):
    if n_clients <= 15:
        pop_size = 60
        generations = 80
    elif n_clients <= 75:
        pop_size = 90
        generations = 120
    else:
        pop_size = 120
        generations = 160

    if NSGA_FUNC.__name__ == "nsga3_2opt_project" and NSGA_MultiObjectiveParams and NSGA_GeneticParams:
        objective_params = NSGA_MultiObjectiveParams(**WEIGHTS)
        genetic_params = NSGA_GeneticParams(
            pop_size=pop_size,
            generations=generations,
            crossover_prob=0.75,
            mutation_prob=0.15,
            two_opt_every=10,
            two_opt_passes=1,
            timeout_s=NSGA_TIMEOUT_S,
            seed=seed,
        )
        return NSGA_FUNC(
            instance=instance,
            objective_params=objective_params,
            genetic_params=genetic_params,
        )

    return NSGA_FUNC(
        instance=instance,
        weights=WEIGHTS,
        pop_size=pop_size,
        generations=generations,
        crossover_prob=0.75,
        mutation_prob=0.15,
        two_opt_every=10,
        two_opt_passes=1,
        timeout_s=NSGA_TIMEOUT_S,
        seed=seed,
    )


def call_backtracking(instance):
    try:
        return BT_FUNC(
            instance=instance,
            weights=WEIGHTS,
            timeout_s=BT_TIMEOUT_S,
            max_operations=BT_MAX_OPERATIONS,
        )
    except TypeError:
        return BT_FUNC(
            instance=instance,
            weights=WEIGHTS,
            timeout_s=BT_TIMEOUT_S,
            max_ops=BT_MAX_OPERATIONS,
        )


def get_attr(obj, names: List[str], default=None):
    if obj is None:
        return default

    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)

    return default


def row_from_result(n, algorithm, status, order, ev, ops, elapsed):
    return {
        "clientes": n,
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
        "operacoes": ops,
        "tempo_execucao_s": elapsed,
        "rota": " -> ".join(map(str, [0] + (order or []) + [0])) if order else None,
    }


# ============================================================
# Execução dos testes
# ============================================================

def run_limit_tests() -> pd.DataFrame:
    rows = []

    backtracking_broken = False
    nsga_broken = False

    for n in NSGA_SIZES:
        print(f"\nInstância com {n} clientes")
        nsga_instance, bt_instance = make_instances(n, seed=7000 + n)

        # NSGA
        if not nsga_broken:
            nsga_status, nsga_order, nsga_eval, nsga_ops, nsga_elapsed, *_ = call_nsga(
                nsga_instance,
                n_clients=n,
                seed=8000 + n,
            )

            rows.append(
                row_from_result(
                    n=n,
                    algorithm="NSGA-III + 2-opt",
                    status=nsga_status,
                    order=nsga_order,
                    ev=nsga_eval,
                    ops=nsga_ops,
                    elapsed=nsga_elapsed,
                )
            )

            print(f"NSGA-III: {nsga_status}, tempo={nsga_elapsed:.4f}s, ops={nsga_ops}")

            if nsga_status == "TIMEOUT" and STOP_NSGA_AFTER_TIMEOUT:
                nsga_broken = True
        else:
            rows.append(
                row_from_result(
                    n=n,
                    algorithm="NSGA-III + 2-opt",
                    status="Não executado após timeout anterior",
                    order=None,
                    ev=None,
                    ops=None,
                    elapsed=None,
                )
            )
            print("NSGA-III: não executado após timeout anterior")

        # Backtracking
        if n <= BT_MAX_N_TO_TRY and not backtracking_broken:
            bt_status, bt_order, bt_eval, bt_ops, bt_elapsed, *_ = call_backtracking(bt_instance)

            rows.append(
                row_from_result(
                    n=n,
                    algorithm="Backtracking",
                    status=bt_status,
                    order=bt_order,
                    ev=bt_eval,
                    ops=bt_ops,
                    elapsed=bt_elapsed,
                )
            )

            print(f"Backtracking: {bt_status}, tempo={bt_elapsed:.4f}s, ops={bt_ops}")

            if bt_status != "OK":
                backtracking_broken = True
        else:
            status = (
                "Não executado após crescimento exponencial"
                if backtracking_broken
                else "Não executado: crescimento fatorial previsto"
            )

            rows.append(
                row_from_result(
                    n=n,
                    algorithm="Backtracking",
                    status=status,
                    order=None,
                    ev=None,
                    ops=None,
                    elapsed=None,
                )
            )
            print(f"Backtracking: {status}")

    return pd.DataFrame(rows)


# ============================================================
# Gráficos
# ============================================================

def save_fig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_time(df: pd.DataFrame, outdir: Path):
    data = df[df["tempo_execucao_s"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for alg in ["NSGA-III + 2-opt", "Backtracking"]:
        d = data[data["algoritmo"] == alg].sort_values("clientes")
        ax.plot(d["clientes"], d["tempo_execucao_s"], marker="o", label=alg)

    ax.set_title("Teste de limite: tempo de execução")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Tempo (s)")
    ax.grid(True)
    ax.legend()

    save_fig(fig, outdir / "grafico_01_tempo_execucao_limites.png")


def plot_operations(df: pd.DataFrame, outdir: Path):
    data = df[df["operacoes"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for alg in ["NSGA-III + 2-opt", "Backtracking"]:
        d = data[data["algoritmo"] == alg].sort_values("clientes")
        ax.plot(d["clientes"], d["operacoes"], marker="o", label=alg)

    ax.set_title("Teste de limite: operações aproximadas")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Operações")
    ax.grid(True)
    ax.legend()

    save_fig(fig, outdir / "grafico_02_operacoes_limites.png")


def plot_status(df: pd.DataFrame, outdir: Path):
    status_to_num = {
        "OK": 3,
        "TIMEOUT": 2,
        "Crescimento exponencial detectado": 1,
        "Não executado após crescimento exponencial": 0,
        "Não executado: crescimento fatorial previsto": 0,
        "Não executado após timeout anterior": 0,
    }

    fig, ax = plt.subplots(figsize=(11, 5))

    width = 0.35
    clientes = sorted(df["clientes"].unique())
    x = np.arange(len(clientes))

    for i, alg in enumerate(["NSGA-III + 2-opt", "Backtracking"]):
        values = []
        for n in clientes:
            row = df[(df["clientes"] == n) & (df["algoritmo"] == alg)]
            if row.empty:
                values.append(0)
            else:
                values.append(status_to_num.get(row.iloc[0]["status"], 0))

        ax.bar(x + i * width, values, width=width, label=alg)

    ax.set_title("Teste de limite: status por número de clientes")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Status")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(clientes)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["não executado", "explosão", "timeout", "OK"])
    ax.grid(axis="y")
    ax.legend()

    save_fig(fig, outdir / "grafico_03_status_algoritmos.png")


def plot_cost(df: pd.DataFrame, outdir: Path):
    data = df[df["valor_escalar"].notna()].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    for alg in ["NSGA-III + 2-opt", "Backtracking"]:
        d = data[data["algoritmo"] == alg].sort_values("clientes")
        ax.plot(d["clientes"], d["valor_escalar"], marker="o", label=alg)

    ax.set_title("Teste de limite: valor escalar encontrado")
    ax.set_xlabel("Número de clientes")
    ax.set_ylabel("Valor escalar")
    ax.grid(True)
    ax.legend()

    save_fig(fig, outdir / "grafico_04_custo_por_tamanho.png")


def plot_nsga_metrics(df: pd.DataFrame, outdir: Path):
    nsga = df[(df["algoritmo"] == "NSGA-III + 2-opt") & (df["valor_escalar"].notna())].copy()

    if nsga.empty:
        return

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
        ax.plot(nsga["clientes"], nsga[metric], marker="o")
        ax.set_title(metric)
        ax.set_xlabel("Clientes")
        ax.grid(True)

    axes[-1].axis("off")
    fig.suptitle("Comportamento das métricas do NSGA-III ao aumentar o problema")

    save_fig(fig, outdir / "grafico_05_metricas_nsga_limite.png")


def generate_graphs(df: pd.DataFrame, outdir: Path):
    plot_time(df, outdir)
    plot_operations(df, outdir)
    plot_status(df, outdir)
    plot_cost(df, outdir)
    plot_nsga_metrics(df, outdir)


# ============================================================
# Main
# ============================================================

def main():
    outdir = Path("resultados_limites")
    outdir.mkdir(exist_ok=True)

    print("Teste de limites iniciado.")
    print(f"NSGA importado: {NSGA_FUNC.__name__}")
    print(f"Backtracking importado: {BT_FUNC.__name__}")

    df = run_limit_tests()

    csv_path = outdir / "resultados_limites.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    generate_graphs(df, outdir)

    print("\nArquivos gerados:")
    print(f"- {csv_path}")
    print(f"- {outdir / 'grafico_01_tempo_execucao_limites.png'}")
    print(f"- {outdir / 'grafico_02_operacoes_limites.png'}")
    print(f"- {outdir / 'grafico_03_status_algoritmos.png'}")
    print(f"- {outdir / 'grafico_04_custo_por_tamanho.png'}")
    print(f"- {outdir / 'grafico_05_metricas_nsga_limite.png'}")

    print("\nLeitura esperada:")
    print("- Backtracking deve quebrar primeiro por crescimento fatorial.")
    print("- NSGA-III deve continuar rodando em instâncias maiores.")
    print("- Se o NSGA atingir TIMEOUT, esse é o limite prático configurado para a heurística.")


if __name__ == "__main__":
    main()
