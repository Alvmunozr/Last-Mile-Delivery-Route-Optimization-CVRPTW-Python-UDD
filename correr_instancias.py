#!/usr/bin/env python3
"""
correr_instancias.py
--------------------
Ejecuta los solvers existentes (exacto y VNS) sobre las 5 instancias de prueba
generadas en instancias/ y consolida los resultados en resultados_instancias.csv.

Reglas aplicadas:
  - Instancias 10, 15, 25 clientes → solver exacto (m4_3_soft) + VNS (m4_4_vns)
  - Instancias 50, 140 clientes    → solo VNS
  - Ningún módulo existente es modificado
  - La transformación de formato se hace aquí, no en los módulos

Flujo por instancia:
  1. Leer ventas + detalle + geo desde instancias/
  2. Construir DataFrame con el esquema de salida de m1_ingesta (sin llamar a m1,
     porque los archivos de instancia ya tienen peso/volumen agregados y
     coordenadas precalculadas que evitan geocodificación externa)
  3. Pasar DataFrame con lat/lon a m2_geo.procesar_geografico(geocodificar=False)
     para construir matrices de distancia Haversine
  4. Pasar por m3_prioridad.procesar_prioridades (sin incluir pendientes del
     historial del profesor, que no corresponde a estas instancias de prueba)
  5. Construir dict de ventanas de tiempo {nodo_id: (a_min, b_min)} desde geo
  6. Correr solver(es) y extraer métricas
  7. Guardar CSV consolidado
"""

import re
import sys
import logging
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Path: el script se puede correr desde cualquier directorio
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from modulos.m2_geo import procesar_geografico
from modulos.m3_prioridad import procesar_prioridades
from modulos.m4_3_soft import resolver_cvrptw_soft, ParametrosSoft
from modulos.m4_4_vns import resolver_vns
from modulos.m6_mapa import generar_mapa

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[Runner] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
INSTANCIAS_DIR = ROOT / "instancias"
RESULTADO_CSV  = ROOT / "resultados_instancias.csv"
MAPAS_DIR      = ROOT / "mapas"

# Parámetros que coinciden con los usados al generar las instancias (metadata)
CAPACIDAD_KG  = 750.0
DEPOSITO_LAT  = -33.4569
DEPOSITO_LON  = -70.6483

# fecha_despacho en todos los archivos ventas_instancia_*.csv
FECHA_OP = "2025-06-16"

# Instancias con n_clientes ≤ UMBRAL_EXACTO también corren el solver exacto
UMBRAL_EXACTO = 25

# Límites de tiempo por tamaño de instancia
TIMEOUT_EXACTO: dict[int, int]   = {10: 120, 15: 180, 25: 300}
TIMEOUT_VNS:    dict[int, float] = {10: 120.0, 15: 120.0, 25: 120.0,
                                     50: 300.0, 140: 600.0}


# =============================================================================
# TRANSFORMACIÓN DE DATOS (instancias → formato m1_ingesta)
# =============================================================================

def _construir_df_ordenes(
    ventas_path: Path,
    detalle_path: Path,
    capacidad_kg: float,
) -> pd.DataFrame:
    """
    Combina ventas_instancia + detalle_instancia en un DataFrame con el esquema
    de salida de m1_ingesta.cargar_ordenes_del_dia():

        numero_orden, rut, nombre_cliente, direccion, fecha_pedido, fecha_despacho,
        monto_pedido, peso_kg, volumen_m3, n_skus, n_unidades, excede_capacidad

    Las diferencias respecto a m1:
      - m1 lee desde datos_ultima_milla/ con columnas en mayúsculas ("Número de Orden")
        y agrega peso/volumen desde el Excel de detalle a nivel SKU.
      - Las instancias de prueba ya vienen con peso/volumen agregados por orden
        y con columnas en minúsculas; solo renombramos y añadimos las columnas
        que m2 y m3 necesitan (n_skus, n_unidades, excede_capacidad).
    """
    df_v = pd.read_csv(ventas_path, dtype={"rut": str})
    df_d = pd.read_csv(detalle_path)

    df = df_v.merge(df_d, on="numero_orden", how="left")

    df = df.rename(columns={
        "peso_total_kg":    "peso_kg",
        "volumen_total_m3": "volumen_m3",
    })

    df["n_skus"]           = 0
    df["n_unidades"]       = 0
    df["excede_capacidad"] = df["peso_kg"] > capacidad_kg

    return df[[
        "numero_orden", "rut", "nombre_cliente", "direccion",
        "fecha_pedido", "fecha_despacho", "monto_pedido",
        "peso_kg", "volumen_m3", "n_skus", "n_unidades", "excede_capacidad",
    ]]


def _agregar_coordenadas(df_ordenes: pd.DataFrame, geo_path: Path) -> pd.DataFrame:
    """
    Añade las columnas lat, lon y geocodificado al DataFrame de órdenes
    usando las coordenadas precalculadas del archivo geo de la instancia.

    m2_geo.procesar_geografico(geocodificar=False) espera que el DataFrame
    ya tenga columnas 'lat' y 'lon' para construir la matriz de distancias.
    """
    df_geo = pd.read_csv(geo_path)
    df_geo = df_geo.rename(columns={"latitud": "lat", "longitud": "lon"})
    df_geo["geocodificado"] = True

    df = df_ordenes.merge(
        df_geo[["numero_orden", "lat", "lon", "geocodificado"]],
        on="numero_orden",
        how="left",
    )
    return df


def _construir_ventanas(df_con_nodo: pd.DataFrame, geo_path: Path) -> dict:
    """
    Construye el dict de ventanas de tiempo {nodo_id: (a_min, b_min)} que
    esperan resolver_cvrptw_soft() y resolver_vns().

    Se hace DESPUÉS de llamar a m2, porque m2 asigna los nodo_id (1-indexed).
    """
    df_geo = pd.read_csv(geo_path)

    merged = df_con_nodo[["numero_orden", "nodo_id"]].merge(
        df_geo[["numero_orden", "ventana_inicio_min", "ventana_fin_min"]],
        on="numero_orden",
        how="left",
    )

    ventanas: dict[int, tuple[float, float]] = {}
    for _, row in merged.iterrows():
        if pd.notna(row["nodo_id"]) and pd.notna(row["ventana_inicio_min"]):
            ventanas[int(row["nodo_id"])] = (
                float(row["ventana_inicio_min"]),
                float(row["ventana_fin_min"]),
            )
    return ventanas


# =============================================================================
# EXTRACCIÓN DE MÉTRICAS
# =============================================================================

def _extraer_metricas(
    resultado,
    instancia_id: str,
    n_clientes: int,
    metodo: str,
) -> dict:
    """Convierte un ResultadoSoft en una fila del CSV de resultados."""
    n_atendidos = resultado.clientes_atendidos or 1   # evitar división por cero
    km          = resultado.km_totales or 1

    return {
        "instancia":            instancia_id,
        "n_clientes":           n_clientes,
        "metodo":               metodo,
        "estado":               resultado.estado,
        "costo_total":          round(resultado.costo_total_clp, 0),
        "km_totales":           round(resultado.km_totales, 2),
        "vehiculos_usados":     resultado.vehiculos_usados,
        "tiempo_seg":           round(resultado.tiempo_resolucion_seg, 1),
        "clientes_con_atraso":  resultado.clientes_con_atraso,
        "gap_vs_exacto":        None,   # se calcula al final si aplica
        "ocupacion_carga_pct":  round(resultado.carga_promedio_pct, 1),
        "densidad_ruta":        round(resultado.clientes_atendidos / km, 3),
        "costo_por_pedido":     round(resultado.costo_total_clp / n_atendidos, 0),
    }


# =============================================================================
# PIPELINE POR INSTANCIA
# =============================================================================

def correr_instancia(inst_id: str, n_clientes: int, semilla: int) -> list[dict]:
    """
    Ejecuta el pipeline completo para una instancia.
    Retorna lista de dicts, uno por método corrido.
    """
    sep = "=" * 65
    logger.info(f"\n{sep}")
    logger.info(f"  Instancia: {inst_id}  |  n_clientes={n_clientes}  |  semilla={semilla}")
    logger.info(sep)

    ventas_path  = INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv"
    detalle_path = INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv"
    geo_path     = INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv"

    # ------------------------------------------------------------------
    # 1. Construir DataFrame con esquema de m1_ingesta (sin llamar a m1)
    # ------------------------------------------------------------------
    df_ordenes = _construir_df_ordenes(ventas_path, detalle_path, CAPACIDAD_KG)
    logger.info(f"Órdenes cargadas: {len(df_ordenes)}")

    # ------------------------------------------------------------------
    # 2. Agregar coordenadas e invocar m2_geo (geocodificar=False)
    # ------------------------------------------------------------------
    df_con_coords = _agregar_coordenadas(df_ordenes, geo_path)

    df_geo, dist, tiempo = procesar_geografico(
        df_con_coords,
        coordenadas_deposito=(DEPOSITO_LAT, DEPOSITO_LON),
        metodo_distancia="haversine",
        geocodificar=False,   # lat/lon precalculadas en geo_instancia_*.csv
    )

    # ------------------------------------------------------------------
    # 3. Prioridades con m3 (sin historial del profesor)
    # ------------------------------------------------------------------
    df_prio, _ = procesar_prioridades(
        df_geo,
        fecha_operacion=FECHA_OP,
        incluir_pendientes=False,   # historial del profesor no aplica aquí
    )

    # ------------------------------------------------------------------
    # 4. Ventanas de tiempo {nodo_id: (a_min, b_min)}
    # ------------------------------------------------------------------
    ventanas = _construir_ventanas(df_geo, geo_path)

    rows: list[dict] = []
    costo_exacto: float | None = None

    # ------------------------------------------------------------------
    # 5a. Solver exacto (m4_3_soft) — solo instancias ≤ UMBRAL_EXACTO
    # ------------------------------------------------------------------
    if n_clientes <= UMBRAL_EXACTO:
        timeout_exacto = TIMEOUT_EXACTO.get(n_clientes, 300)
        params_exacto  = ParametrosSoft(Q=CAPACIDAD_KG, tiempo_limite_seg=timeout_exacto)

        logger.info(f"[Exacto] Resolviendo (timeout={timeout_exacto}s)...")
        res_exacto = resolver_cvrptw_soft(
            df_prio,
            dist,
            tiempo,
            params=params_exacto,
            ventanas_tiempo=ventanas,
            fecha_operacion=FECHA_OP,
        )

        row_exacto = _extraer_metricas(res_exacto, inst_id, n_clientes, "exacto")
        rows.append(row_exacto)

        if res_exacto.costo_total_clp > 0:
            costo_exacto = res_exacto.costo_total_clp

        generar_mapa(
            res_exacto, df_geo,
            (DEPOSITO_LAT, DEPOSITO_LON),
            MAPAS_DIR / f"mapa_{inst_id}_exacto.html",
            titulo=f"Exacto — {inst_id} ({n_clientes} clientes)",
        )

        logger.info(
            f"[Exacto] estado={res_exacto.estado} | "
            f"costo={res_exacto.costo_total_clp:,.0f} CLP | "
            f"km={res_exacto.km_totales:.1f} | "
            f"veh={res_exacto.vehiculos_usados} | "
            f"t={res_exacto.tiempo_resolucion_seg:.1f}s"
        )

    # ------------------------------------------------------------------
    # 5b. Solver VNS (m4_4_vns) — todas las instancias
    # ------------------------------------------------------------------
    timeout_vns = TIMEOUT_VNS.get(n_clientes, 300.0)
    params_vns  = ParametrosSoft(Q=CAPACIDAD_KG)

    logger.info(f"[VNS] Resolviendo (tiempo_max={timeout_vns}s, semilla={semilla})...")
    res_vns = resolver_vns(
        df_prio,
        dist,
        tiempo,
        params=params_vns,
        ventanas_tiempo=ventanas,
        fecha_operacion=FECHA_OP,
        tiempo_max_seg=timeout_vns,
        semilla=semilla,
    )

    row_vns = _extraer_metricas(res_vns, inst_id, n_clientes, "vns")

    # gap_vs_exacto: diferencia porcentual respecto al solver exacto (cuando aplica)
    if costo_exacto is not None and costo_exacto > 0 and res_vns.costo_total_clp > 0:
        row_vns["gap_vs_exacto"] = round(
            (res_vns.costo_total_clp - costo_exacto) / costo_exacto * 100, 2
        )

    rows.append(row_vns)

    generar_mapa(
        res_vns, df_geo,
        (DEPOSITO_LAT, DEPOSITO_LON),
        MAPAS_DIR / f"mapa_{inst_id}_vns.html",
        titulo=f"VNS — {inst_id} ({n_clientes} clientes)",
    )

    logger.info(
        f"[VNS]   estado={res_vns.estado} | "
        f"costo={res_vns.costo_total_clp:,.0f} CLP | "
        f"km={res_vns.km_totales:.1f} | "
        f"veh={res_vns.vehiculos_usados} | "
        f"t={res_vns.tiempo_resolucion_seg:.1f}s"
    )

    return rows


# =============================================================================
# MAIN
# =============================================================================

def _parse_instancia_id(filename: str) -> tuple[str, int, int]:
    """
    De 'ventas_instancia_10c_s42.csv' extrae ('10c_s42', 10, 42).
    """
    m = re.search(r"_(\d+)c_s(\d+)\.csv$", filename)
    if not m:
        raise ValueError(f"Nombre de archivo inesperado: {filename}")
    n = int(m.group(1))
    s = int(m.group(2))
    return f"{n}c_s{s}", n, s


def main() -> None:
    ventas_files = sorted(INSTANCIAS_DIR.glob("ventas_instancia_*.csv"))
    if not ventas_files:
        logger.error(f"No se encontraron archivos ventas_instancia_*.csv en {INSTANCIAS_DIR}")
        sys.exit(1)

    logger.info(f"Instancias encontradas: {len(ventas_files)}")
    for vf in ventas_files:
        logger.info(f"  {vf.name}")

    todos_resultados: list[dict] = []

    for vf in ventas_files:
        try:
            inst_id, n_clientes, semilla = _parse_instancia_id(vf.name)
        except ValueError as e:
            logger.warning(f"Saltando {vf.name}: {e}")
            continue

        try:
            rows = correr_instancia(inst_id, n_clientes, semilla)
            todos_resultados.extend(rows)
        except Exception as exc:
            logger.error(f"Error en instancia {inst_id}: {exc}", exc_info=True)

    if not todos_resultados:
        logger.error("No se generaron resultados.")
        sys.exit(1)

    # Columnas en el orden solicitado (+ estado para diagnóstico)
    columnas = [
        "instancia", "n_clientes", "metodo", "estado",
        "costo_total", "km_totales", "vehiculos_usados",
        "tiempo_seg", "clientes_con_atraso", "gap_vs_exacto",
        "ocupacion_carga_pct", "densidad_ruta", "costo_por_pedido",
    ]

    df_res = pd.DataFrame(todos_resultados, columns=columnas)
    df_res.to_csv(RESULTADO_CSV, index=False)

    sep = "=" * 70
    print(f"\n{sep}")
    print("RESUMEN DE RESULTADOS")
    print(sep)
    print(df_res.to_string(index=False))
    print(sep)
    print(f"\nResultados guardados en: {RESULTADO_CSV}\n")


if __name__ == "__main__":
    main()
