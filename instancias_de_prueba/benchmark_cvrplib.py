# =============================================================================
# BENCHMARK CVRPLIB — Evalúa el VNS del Módulo 4.4 en instancias estándar
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
#
# Uso:
#   python instancias_de_prueba/benchmark_cvrplib.py                   → todas las instancias, 60s y 120s
#   python instancias_de_prueba/benchmark_cvrplib.py 60 120 300        → todas, tiempos custom
#   python instancias_de_prueba/benchmark_cvrplib.py E-n33-k4.vrp 60  → solo esa instancia
#
# Instancias soportadas (todas EUC_2D):
#   E-n33-k4    —  32 clientes, Q=8000,  óptimo 835
#   B-n57-k9    —  56 clientes, Q=100,   óptimo 1598
#   A-n80-k10   —  79 clientes, Q=100,   óptimo 1763
#   M-n200-k17  — 199 clientes, Q=200,   mejor conocido 1373
#   tai385      — 385 clientes, Q=65,    mejor conocido 24431.44
#   Golden_20   — 420 clientes, Q=200,   mejor conocido 1820.09
# =============================================================================

import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modulos.m4_3_soft import ParametrosSoft
from modulos.m4_4_vns import resolver_vns


# =============================================================================
# REGISTRO DE ÓPTIMOS CONOCIDOS (fallback si no parseable del COMMENT)
# =============================================================================

OPTIMOS_CONOCIDOS: dict[str, float] = {
    "E-n33-k4":    835.0,
    "B-n57-k9":   1598.0,
    "A-n80-k10":  1763.0,
    "M-n200-k17": 1373.0,
    "Tai385":     24431.44,
    "Golden_20":  1820.09,
}

# Número de vehículos de referencia por instancia (extraído del nombre o COMMENT)
VEHICULOS_REF: dict[str, int] = {
    "E-n33-k4":    4,
    "B-n57-k9":    9,
    "A-n80-k10":  10,
    "M-n200-k17": 17,
    "Tai385":     None,
    "Golden_20":  None,
}


# =============================================================================
# PARSER DE ARCHIVOS .VRP (FORMATO CVRPLIB)
# =============================================================================

def _parsear_optimo_comment(comment: str) -> float | None:
    """
    Intenta extraer el valor óptimo/mejor conocido del campo COMMENT.

    Formatos soportados:
        "... Optimal value: 1763 ..."         → 1763.0
        "... Best Value: 1373 ..."            → 1373.0
        "... Optimal value: 835)"             → 835.0
        "1820.09"                             → 1820.09  (solo número)
        "24431.44"                            → 24431.44
    """
    # Patrón: "Optimal value" o "Best Value" seguido de número
    m = re.search(r"(?:Optimal value|Best Value)[:\s]+([\d.]+)", comment, re.IGNORECASE)
    if m:
        return float(m.group(1))
    # Fallback: el comment es directamente un número
    m = re.fullmatch(r"\s*([\d.]+)\s*", comment)
    if m:
        return float(m.group(1))
    return None


def parsear_vrp(ruta_archivo: str) -> dict:
    """
    Lee un archivo .vrp en formato CVRPLIB estándar (EUC_2D).

    Conversión de índices:
        CVRPLIB numera nodos desde 1 (nodo 1 = depósito).
        Internamente: nodo 0 = depósito (se resta 1 a todos los ids).

    Distancias EUC_2D:
        dist(i,j) = round(sqrt((xi-xj)² + (yi-yj)²))  — entero, igual que CVRPLIB.

    Retorna dict con:
        nombre, dimension, capacidad, deposito, optimo_conocido,
        vehiculos_ref, coordenadas, demandas, dist, clientes
    """
    ruta = Path(ruta_archivo)
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {ruta_archivo}")

    nombre          = ruta.stem
    dimension       = 0
    capacidad       = 0
    deposito        = 0
    comment_raw     = ""
    coordenadas: dict[int, tuple[float, float]] = {}
    demandas:    dict[int, float] = {}
    seccion_actual  = None
    depot_vrp_id    = 1

    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea or linea.upper() == "EOF":
                continue

            # --- Cabecera clave:valor ---
            if ":" in linea and not linea[0].isdigit() and not linea[0] == "-":
                clave, _, valor = linea.partition(":")
                clave = clave.strip().upper()
                valor = valor.strip()
                if clave == "NAME":
                    nombre = valor
                elif clave == "COMMENT":
                    comment_raw = valor
                elif clave == "DIMENSION":
                    dimension = int(valor)
                elif clave == "CAPACITY":
                    capacidad = int(float(valor))
                seccion_actual = None
                continue

            # --- Marcadores de sección ---
            linea_upper = linea.upper()
            if "NODE_COORD_SECTION" in linea_upper:
                seccion_actual = "COORD"
                continue
            if "DEMAND_SECTION" in linea_upper:
                seccion_actual = "DEMAND"
                continue
            if "DEPOT_SECTION" in linea_upper:
                seccion_actual = "DEPOT"
                continue

            partes = linea.split()

            if seccion_actual == "COORD" and len(partes) >= 3:
                vrp_id = int(partes[0])
                x, y   = float(partes[1]), float(partes[2])
                coordenadas[vrp_id - 1] = (x, y)

            elif seccion_actual == "DEMAND" and len(partes) >= 2:
                vrp_id = int(partes[0])
                demandas[vrp_id - 1] = float(partes[1])

            elif seccion_actual == "DEPOT":
                if partes[0] == "-1":
                    seccion_actual = None
                else:
                    depot_vrp_id = int(partes[0])
                    deposito = depot_vrp_id - 1

    # Depósito con demanda 0
    demandas[deposito] = 0.0

    clientes = sorted(n for n in coordenadas if n != deposito)

    # Matriz de distancias EUC_2D (enteras)
    todos = [deposito] + clientes
    dist: dict[tuple[int, int], float] = {}
    for i in todos:
        xi, yi = coordenadas[i]
        for j in todos:
            if i == j:
                continue
            xj, yj = coordenadas[j]
            dist[i, j] = round(math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2))

    # Óptimo: desde COMMENT, luego registro, luego None
    optimo = _parsear_optimo_comment(comment_raw)
    if optimo is None:
        optimo = OPTIMOS_CONOCIDOS.get(nombre)

    # Vehículos de referencia: desde nombre (patrón -kN), luego registro
    veh_ref = None
    m = re.search(r"-k(\d+)", nombre, re.IGNORECASE)
    if m:
        veh_ref = int(m.group(1))
    else:
        veh_ref = VEHICULOS_REF.get(nombre)

    return {
        "nombre":       nombre,
        "dimension":    dimension,
        "capacidad":    capacidad,
        "deposito":     deposito,
        "optimo":       optimo,
        "vehiculos_ref": veh_ref,
        "coordenadas":  coordenadas,
        "demandas":     demandas,
        "dist":         dist,
        "clientes":     clientes,
    }


# =============================================================================
# ADAPTADOR PARA resolver_vns()
# =============================================================================

def construir_entradas_vns(datos: dict):
    """
    Convierte datos del .vrp al formato de resolver_vns().

    Para benchmarking CVRP puro (FO = distancia total):
        c_km=1, c_fijo=0, alpha=0, beta=0, T_max=∞, ventanas abiertas.
    """
    clientes = datos["clientes"]
    demandas = datos["demandas"]
    dist     = datos["dist"]

    df_ordenes = pd.DataFrame([
        {"numero_orden": f"C{c:03d}", "nodo_id": c, "peso_kg": demandas[c]}
        for c in clientes
    ])

    tiempo = dict(dist)   # irrelevante con ventanas abiertas

    ventanas_tiempo = {n: (0.0, 1e9) for n in clientes}
    ventanas_tiempo[0] = (0.0, 1e9)

    # M_veh: al menos ceil(demanda_total / Q), con margen del 20%
    demanda_total = sum(demandas[c] for c in clientes)
    m_veh_min = math.ceil(demanda_total / datos["capacidad"])
    m_veh = max(m_veh_min, datos.get("vehiculos_ref") or 0) + max(2, round(m_veh_min * 0.2))

    params = ParametrosSoft(
        Q               = float(datos["capacidad"]),
        c_km            = 1.0,
        c_fijo_vehiculo = 0.0,
        alpha_clp_min   = 0.0,
        beta_clp_min    = 0.0,
        T_max_min       = 1e9,
        a_deposito      = 0.0,
        b_deposito      = 1e9,
        M_veh           = m_veh,
        tiempo_limite_seg = 300,
    )

    return df_ordenes, dist, tiempo, params, ventanas_tiempo


# =============================================================================
# BENCHMARK DE UNA INSTANCIA
# =============================================================================

# Configuraciones de estancamiento para el benchmark
CONFIGS_ESTANCAMIENTO = [
    {"max_iter_sin_mejora": 40,  "umbral_mejora_pct": 0.01, "label": "40iter/0.01%"},
    {"max_iter_sin_mejora": 40,  "umbral_mejora_pct": 0.05, "label": "40iter/0.05%"},
    {"max_iter_sin_mejora": 80,  "umbral_mejora_pct": 0.01, "label": "80iter/0.01%"},
]


def benchmark_instancia(ruta_vrp: Path, configs: list[dict]) -> list[dict]:
    """
    Ejecuta el VNS sobre una instancia con cada configuración de estancamiento.

    configs: lista de dicts con claves max_iter_sin_mejora, umbral_mejora_pct, label
    """
    datos = parsear_vrp(str(ruta_vrp))
    df_ordenes, dist, tiempo, params, ventanas_tiempo = construir_entradas_vns(datos)

    n_clientes = len(datos["clientes"])
    optimo     = datos["optimo"]
    veh_ref    = datos["vehiculos_ref"]

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  {datos['nombre']}  |  {n_clientes} clientes  |  Q={datos['capacidad']}"
          f"  |  Óptimo: {optimo if optimo else 'desconocido'}"
          + (f"  |  Veh ref: {veh_ref}" if veh_ref else ""))
    print(sep)

    resultados = []

    for cfg in configs:
        label     = cfg["label"]
        max_iter  = cfg["max_iter_sin_mejora"]
        umbral    = cfg["umbral_mejora_pct"]

        print(f"\n  → Config {label} ...")
        t0  = time.time()
        res = resolver_vns(
            df_ordenes          = df_ordenes,
            dist                = dist,
            tiempo              = tiempo,
            params              = params,
            ventanas_tiempo     = ventanas_tiempo,
            fecha_operacion     = datos["nombre"],
            tiempo_max_seg      = 600.0,        # safety stop
            max_iter_sin_mejora = max_iter,
            umbral_mejora_pct   = umbral,
            kmax                = 3,
            semilla             = 42,
        )
        t_elapsed = time.time() - t0
        dist_vns  = res.km_totales

        gap_str = "N/A"
        if optimo and optimo > 0:
            gap = (dist_vns - optimo) / optimo * 100
            gap_str = f"{gap:+.2f}%"

        # Extraer motivo de parada del log (está en resultado.estado o en el log)
        # Lo inferimos del tiempo: si t_elapsed < 590s → estancamiento
        motivo = "Estancamiento" if t_elapsed < 590 else "Safety stop"

        # Extraer iteraciones del log no es directo; guardamos lo que tenemos
        resultados.append({
            "instancia":      datos["nombre"],
            "n_clientes":     n_clientes,
            "capacidad":      datos["capacidad"],
            "optimo":         optimo,
            "vehiculos_ref":  veh_ref,
            "config_label":   label,
            "max_iter":       max_iter,
            "umbral_pct":     umbral,
            "distancia":      dist_vns,
            "gap_str":        gap_str,
            "vehiculos":      res.vehiculos_usados,
            "t_real":         t_elapsed,
            "motivo":         motivo,
            "rutas":          res.rutas,
        })

        print(f"     Dist={dist_vns:.0f}  Gap={gap_str}  "
              f"Veh={res.vehiculos_usados}  Tiempo={t_elapsed:.1f}s  [{motivo}]")

    return resultados


# =============================================================================
# TABLA RESUMEN FINAL
# =============================================================================

def imprimir_resumen(todos_resultados: list[dict]) -> None:
    from collections import defaultdict

    sep = "=" * 95
    print(f"\n\n{sep}")
    print("  RESUMEN GLOBAL — BENCHMARK CVRPLIB  (criterio: estancamiento)")
    print(sep)
    print(
        f"  {'Instancia':<18} {'Óptimo':>8}  "
        f"{'Config':<16} {'Dist':>7} {'Gap%':>8} {'Veh':>4} {'Tiempo':>7}  Motivo"
    )
    print(f"{'─'*95}")

    por_instancia: dict[str, list[dict]] = defaultdict(list)
    for r in todos_resultados:
        por_instancia[r["instancia"]].append(r)

    for instancia, filas in por_instancia.items():
        optimo  = filas[0]["optimo"]
        opt_str = f"{optimo:.0f}" if optimo else "?"
        primera = True
        for r in filas:
            inst_col = instancia if primera else ""
            opt_col  = opt_str   if primera else ""
            primera  = False
            print(
                f"  {inst_col:<18} {opt_col:>8}  "
                f"{r['config_label']:<16} {r['distancia']:>7.0f} {r['gap_str']:>8} "
                f"{r['vehiculos']:>4} {r['t_real']:>6.1f}s  {r['motivo']}"
            )
        print(f"{'─'*95}")

    print("  Gap = (VNS − Óptimo) / Óptimo × 100")
    print(f"{sep}\n")


# =============================================================================
# MAIN
# =============================================================================

def _seleccionar_instancias(carpeta: Path) -> list[Path]:
    """
    Pregunta interactivamente si ejecutar todas las instancias o solo una.
    Retorna la lista de archivos .vrp a procesar.
    """
    disponibles = sorted(carpeta.glob("*.vrp"))

    if not disponibles:
        print(f"No se encontraron archivos .vrp en {carpeta}")
        sys.exit(1)

    sep = "=" * 60
    print(f"\n{sep}")
    print("  BENCHMARK CVRPLIB — Selección de instancias")
    print(sep)
    print("  Instancias disponibles:")
    for i, f in enumerate(disponibles, start=1):
        print(f"    [{i}] {f.name}")
    print(f"    [0] Todas ({len(disponibles)} instancias)")
    print(sep)

    while True:
        respuesta = input("  Ingresa el número de la instancia (o 0 para todas): ").strip()
        if respuesta == "0":
            print(f"  → Se ejecutarán todas las instancias.\n")
            return disponibles
        if respuesta.isdigit() and 1 <= int(respuesta) <= len(disponibles):
            elegida = disponibles[int(respuesta) - 1]
            print(f"  → Instancia seleccionada: {elegida.name}\n")
            return [elegida]
        print(f"  Opción inválida. Ingresa un número entre 0 y {len(disponibles)}.")


def _seleccionar_configs() -> list[dict]:
    """
    Pregunta interactivamente qué configuraciones de estancamiento ejecutar.
    Retorna lista de configs seleccionadas.
    """
    print("  Configuraciones de estancamiento disponibles:")
    for i, cfg in enumerate(CONFIGS_ESTANCAMIENTO, start=1):
        print(f"    [{i}] {cfg['label']}  "
              f"(max_iter={cfg['max_iter_sin_mejora']}, umbral={cfg['umbral_mejora_pct']}%)")
    print(f"    [0] Todas ({len(CONFIGS_ESTANCAMIENTO)} configuraciones)")

    while True:
        respuesta = input("  Ingresa el número de la configuración (o 0 para todas): ").strip()
        if respuesta == "0":
            print(f"  → Se ejecutarán todas las configuraciones.\n")
            return CONFIGS_ESTANCAMIENTO
        if respuesta.isdigit() and 1 <= int(respuesta) <= len(CONFIGS_ESTANCAMIENTO):
            elegida = CONFIGS_ESTANCAMIENTO[int(respuesta) - 1]
            print(f"  → Configuración seleccionada: {elegida['label']}\n")
            return [elegida]
        print(f"  Opción inválida. Ingresa un número entre 0 y {len(CONFIGS_ESTANCAMIENTO)}.")


def main():
    carpeta = Path(__file__).resolve().parent

    args         = sys.argv[1:]
    archivos_cli = [Path(a) for a in args if a.endswith(".vrp")]

    if archivos_cli:
        # Modo CLI: archivo(s) explícito(s), todas las configs
        archivos = archivos_cli
        configs  = CONFIGS_ESTANCAMIENTO
    else:
        # Modo interactivo
        archivos = _seleccionar_instancias(carpeta)
        configs  = _seleccionar_configs()

    if not archivos:
        print("No se encontraron archivos .vrp en", carpeta)
        sys.exit(1)

    print(f"\nInstancias  : {[f.name for f in archivos]}")
    print(f"Configs     : {[c['label'] for c in configs]}")
    print(f"Safety stop : 600s\n")

    todos_resultados = []
    for ruta in archivos:
        try:
            resultados = benchmark_instancia(ruta, configs)
            todos_resultados.extend(resultados)
        except Exception as exc:
            print(f"\n  ERROR en {ruta.name}: {exc}")
            import traceback
            traceback.print_exc()

    if todos_resultados:
        imprimir_resumen(todos_resultados)


if __name__ == "__main__":
    main()
