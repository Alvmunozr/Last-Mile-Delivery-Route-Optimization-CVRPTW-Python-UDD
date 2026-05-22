#!/usr/bin/env python3
"""
analisis_sensibilidad.py
------------------------
Análisis de sensibilidad de parámetros del modelo CVRPTW-Soft sobre la
instancia de 50 clientes (50c_s45), usando exclusivamente el solver VNS.

Estrategia: One-At-a-Time (OAT)
  - Se varía un parámetro a la vez manteniendo los demás en su valor base.
  - Se usa semilla fija (42) y tiempo máximo de 120 s por corrida.

Parámetros analizados:
  1. Capacidad vehicular Q         [600, 675, 750*, 825, 900] kg
  2. Velocidad urbana              [20, 25*, 30, 35] km/h
  3. Costo por km c_km             [176, 198, 220*, 242, 264] CLP/km
  4. Costo fijo vehículo           [45k, 55k, 65k*, 75k, 85k] CLP/día
  5. Penalización por atraso α     [50, 83.33*, 120, 200] CLP/min
  6. Tiempo de servicio            [10, 15*, 20, 25] min/cliente
  7. Ancho de ventanas de tiempo   [estrecha 2h, mediana 4h*, amplia 6h]

* = valor base

Salidas:
  - sensibilidad_resultados.csv
  - Resumen en consola ordenado por impacto en costo total
"""

import sys
import logging
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Importar funciones de transformación de correr_instancias.py
# (la instancia se lee con la misma lógica; no duplicamos código)
# ---------------------------------------------------------------------------
from correr_instancias import (
    _construir_df_ordenes,
    _agregar_coordenadas,
    _construir_ventanas,
    INSTANCIAS_DIR,
    DEPOSITO_LAT,
    DEPOSITO_LON,
    CAPACIDAD_KG,
    FECHA_OP,
)
from modulos.m2_geo import procesar_geografico
from modulos.m3_prioridad import procesar_prioridades
from modulos.m4_3_soft import ParametrosSoft
from modulos.m4_4_vns import resolver_vns

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,          # silenciamos INFO de los submódulos
    format="[Sensibilidad] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)       # pero sí mostramos nuestros propios mensajes

# ---------------------------------------------------------------------------
# Configuración del experimento
# ---------------------------------------------------------------------------
INSTANCIA_ID  = "50c_s45"
N_CLIENTES    = 50
SEMILLA       = 42
TIEMPO_MAX    = 120.0               # segundos por corrida VNS
RESULTADO_CSV = ROOT / "sensibilidad_resultados.csv"

# Valores base (OAT: todos los demás parámetros se fijan aquí)
BASE = dict(
    Q               = 750.0,        # kg capacidad vehicular
    velocidad_kmh   = 25.0,         # km/h velocidad urbana
    c_km            = 220.0,        # CLP/km
    c_fijo_vehiculo = 65_000.0,     # CLP/vehículo/día
    alpha_clp_min   = 5_000 / 60,   # CLP/min de atraso ≈ 83.33
    t_servicio_min  = 15.0,         # min por cliente
    ancho_ventana_h = 4.0,          # horas (≈ ventanas medianas generadas)
)

# Grillas de valores por parámetro (incluyen el valor base)
GRILLAS = {
    "Q":               [600, 675, 750, 825, 900],
    "velocidad_kmh":   [20, 25, 30, 35],
    "c_km":            [176, 198, 220, 242, 264],
    "c_fijo_vehiculo": [45_000, 55_000, 65_000, 75_000, 85_000],
    "alpha_clp_min":   [50, 5_000 / 60, 120, 200],
    "t_servicio_min":  [10, 15, 20, 25],
    "ancho_ventana_h": [2.0, 4.0, 6.0],
}

# Etiquetas legibles para el CSV
ETIQUETAS = {
    "Q":               "capacidad_kg",
    "velocidad_kmh":   "velocidad_kmh",
    "c_km":            "costo_por_km",
    "c_fijo_vehiculo": "costo_fijo_vehiculo",
    "alpha_clp_min":   "penalizacion_atraso_min",
    "t_servicio_min":  "tiempo_servicio_min",
    "ancho_ventana_h": "ancho_ventana_horas",
}


# =============================================================================
# CARGA DE INSTANCIA (se hace UNA sola vez)
# =============================================================================

def cargar_instancia(inst_id: str, velocidad_base: float):
    """
    Lee ventas + detalle + geo, pasa por m2 y m3, y retorna:
        df_prio   : DataFrame priorizado con nodo_id, lat, lon, peso_kg
        dist      : dict {(i,j): km}   — solo depende de coordenadas, no de velocidad
        tiempo_base: dict {(i,j): min} — construido con velocidad_base
        ventanas_base: dict {nodo_id: (a_min, b_min)} del archivo geo
    """
    ventas_path  = INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv"
    detalle_path = INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv"
    geo_path     = INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv"

    df_ordenes   = _construir_df_ordenes(ventas_path, detalle_path, CAPACIDAD_KG)
    df_con_coords = _agregar_coordenadas(df_ordenes, geo_path)

    df_geo, dist, tiempo_base = procesar_geografico(
        df_con_coords,
        coordenadas_deposito=(DEPOSITO_LAT, DEPOSITO_LON),
        metodo_distancia="haversine",
        velocidad_kmh=velocidad_base,
        geocodificar=False,
    )

    df_prio, _ = procesar_prioridades(
        df_geo,
        fecha_operacion=FECHA_OP,
        incluir_pendientes=False,
    )

    ventanas_base = _construir_ventanas(df_geo, geo_path)

    logger.info(
        f"Instancia {inst_id} cargada — "
        f"{len(df_prio)} clientes | "
        f"{len(ventanas_base)} ventanas"
    )
    return df_prio, dist, tiempo_base, ventanas_base


# =============================================================================
# REESCALADO DE TIEMPO PARA VARIACIÓN DE VELOCIDAD
# =============================================================================

def _reescalar_tiempo(dist: dict, velocidad_kmh: float) -> dict:
    """Recalcula la matriz de tiempos desde dist para una velocidad dada."""
    return {
        (i, j): (km / velocidad_kmh * 60)
        for (i, j), km in dist.items()
    }


# =============================================================================
# VARIACIÓN DE ANCHO DE VENTANAS
# =============================================================================

def _ajustar_ventanas(ventanas_base: dict, ancho_horas: float) -> dict:
    """
    Crea nuevas ventanas centradas en el punto medio de cada ventana original,
    con el ancho especificado (en horas), clampeadas a [540, 1140].

    Si ancho_horas == 4.0 (base), retorna las ventanas originales sin cambio
    para mantener la fidelidad al dataset generado.
    """
    if ancho_horas == BASE["ancho_ventana_h"]:
        return ventanas_base   # caso base: se usan las ventanas del geo file

    ancho_min  = ancho_horas * 60
    mitad      = ancho_min / 2
    nuevas: dict[int, tuple[float, float]] = {}

    for nodo, (a, b) in ventanas_base.items():
        centro = (a + b) / 2
        nueva_a = max(540.0, centro - mitad)
        nueva_b = min(1140.0, centro + mitad)
        nuevas[nodo] = (nueva_a, nueva_b)

    return nuevas


# =============================================================================
# CONSTRUCCIÓN DE PARÁMETROS PARA CADA CORRIDA
# =============================================================================

def _construir_params(override: dict) -> ParametrosSoft:
    """
    Mezcla los valores BASE con el override del parámetro variado.
    Los campos que no están en ParametrosSoft (ancho_ventana_h, velocidad_kmh)
    se excluyen — se manejan externamente.
    """
    p = {k: v for k, v in BASE.items()
         if k not in ("ancho_ventana_h", "velocidad_kmh")}
    p.update({k: v for k, v in override.items()
              if k not in ("ancho_ventana_h", "velocidad_kmh")})

    return ParametrosSoft(
        Q               = p["Q"],
        c_km            = p["c_km"],
        c_fijo_vehiculo = p["c_fijo_vehiculo"],
        alpha_clp_min   = p["alpha_clp_min"],
        beta_clp_min    = p["alpha_clp_min"],   # beta sigue a alpha (supuesto del capstone)
        t_servicio_min  = p["t_servicio_min"],
        M_veh           = 20,                    # pool amplio para instancias grandes
    )


# =============================================================================
# EXTRACCIÓN DE MÉTRICAS
# =============================================================================

def _extraer_fila(resultado, parametro: str, valor, delta_pct: float) -> dict:
    n  = resultado.clientes_atendidos or 1
    km = resultado.km_totales or 1
    return {
        "parametro_variado":   ETIQUETAS[parametro],
        "valor":               round(valor, 4) if isinstance(valor, float) else valor,
        "costo_total":         round(resultado.costo_total_clp, 0),
        "km_totales":          round(resultado.km_totales, 2),
        "vehiculos_usados":    resultado.vehiculos_usados,
        "clientes_con_atraso": resultado.clientes_con_atraso,
        "ocupacion_carga_pct": round(resultado.carga_promedio_pct, 1),
        "densidad_ruta":       round(n / km, 3),
        "costo_por_pedido":    round(resultado.costo_total_clp / n, 0),
        "tiempo_seg":          round(resultado.tiempo_resolucion_seg, 1),
        "delta_costo_pct":     round(delta_pct, 2),
    }


# =============================================================================
# EJECUCIÓN DE UNA CORRIDA VNS
# =============================================================================

def _correr_vns(
    df_prio: pd.DataFrame,
    dist: dict,
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
    label: str,
):
    logger.info(f"  → {label}")
    return resolver_vns(
        df_prio,
        dist,
        tiempo,
        params=params,
        ventanas_tiempo=ventanas,
        fecha_operacion=FECHA_OP,
        tiempo_max_seg=TIEMPO_MAX,
        semilla=SEMILLA,
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    sep = "=" * 70

    # ------------------------------------------------------------------
    # 1. Cargar instancia UNA sola vez con la velocidad base
    # ------------------------------------------------------------------
    logger.info(f"\n{sep}")
    logger.info(f"  Cargando instancia {INSTANCIA_ID} ({N_CLIENTES} clientes)")
    logger.info(sep)

    df_prio, dist, tiempo_base, ventanas_base = cargar_instancia(
        INSTANCIA_ID, BASE["velocidad_kmh"]
    )

    # ------------------------------------------------------------------
    # 2. Corrida BASE (todos los parámetros en su valor por defecto)
    # ------------------------------------------------------------------
    logger.info("\n[Base] Ejecutando caso base...")
    params_base = _construir_params({})

    res_base = _correr_vns(
        df_prio, dist, tiempo_base, ventanas_base,
        params_base, "BASE"
    )
    costo_base = res_base.costo_total_clp
    logger.info(
        f"[Base] costo={costo_base:,.0f} CLP | km={res_base.km_totales:.1f} | "
        f"veh={res_base.vehiculos_usados} | t={res_base.tiempo_resolucion_seg:.1f}s"
    )

    filas: list[dict] = [_extraer_fila(res_base, "Q", BASE["Q"], 0.0)]
    # Marcamos la fila base con etiqueta especial
    filas[0]["parametro_variado"] = "BASE"

    # ------------------------------------------------------------------
    # 3. Experimentos OAT
    # ------------------------------------------------------------------
    n_total = sum(len(v) for v in GRILLAS.values())
    corrida = 0

    for param, valores in GRILLAS.items():
        logger.info(f"\n{'─'*60}")
        logger.info(f"  Variando: {ETIQUETAS[param]}")
        logger.info(f"{'─'*60}")

        for valor in valores:
            corrida += 1

            # Determinar tiempo y ventanas para esta corrida
            if param == "velocidad_kmh":
                tiempo_c  = _reescalar_tiempo(dist, valor)
                ventanas_c = ventanas_base
            else:
                tiempo_c  = tiempo_base
                ventanas_c = ventanas_base if param != "ancho_ventana_h" \
                             else _ajustar_ventanas(ventanas_base, valor)

            params_c = _construir_params({param: valor})

            label = f"[{corrida}/{n_total}] {ETIQUETAS[param]}={valor}"
            res = _correr_vns(df_prio, dist, tiempo_c, ventanas_c, params_c, label)

            delta = (
                (res.costo_total_clp - costo_base) / costo_base * 100
                if costo_base > 0 else 0.0
            )

            logger.info(
                f"      costo={res.costo_total_clp:,.0f} CLP "
                f"({delta:+.1f}%) | km={res.km_totales:.1f} | "
                f"veh={res.vehiculos_usados} | "
                f"atraso={res.clientes_con_atraso}"
            )

            filas.append(_extraer_fila(res, param, valor, delta))

    # ------------------------------------------------------------------
    # 4. Guardar CSV
    # ------------------------------------------------------------------
    df_res = pd.DataFrame(filas, columns=[
        "parametro_variado", "valor",
        "costo_total", "km_totales", "vehiculos_usados",
        "clientes_con_atraso", "ocupacion_carga_pct",
        "densidad_ruta", "costo_por_pedido",
        "tiempo_seg", "delta_costo_pct",
    ])
    df_res.to_csv(RESULTADO_CSV, index=False)
    logger.info(f"\nResultados guardados en: {RESULTADO_CSV}")

    # ------------------------------------------------------------------
    # 5. Resumen: impacto máximo por parámetro
    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("  RESUMEN — IMPACTO EN COSTO TOTAL (δ% respecto al caso base)")
    print(sep)

    impactos: list[tuple[str, float, float, float]] = []

    for param in GRILLAS:
        etiq = ETIQUETAS[param]
        sub = df_res[df_res["parametro_variado"] == etiq]["delta_costo_pct"]
        if sub.empty:
            continue
        rango = sub.max() - sub.min()
        max_positivo = sub.max()
        max_negativo = sub.min()
        impactos.append((etiq, rango, max_positivo, max_negativo))

    impactos.sort(key=lambda x: x[1], reverse=True)

    print(f"  {'Parámetro':<30} {'Rango Δ%':>10} {'Max +Δ%':>10} {'Max −Δ%':>10}")
    print(f"  {'─'*30} {'─'*10} {'─'*10} {'─'*10}")
    for etiq, rango, maxp, maxn in impactos:
        print(f"  {etiq:<30} {rango:>10.1f} {maxp:>10.1f} {maxn:>10.1f}")

    print(f"\n  Parámetro de mayor impacto: {impactos[0][0]}")
    print(f"  Rango de variación del costo: {impactos[0][1]:.1f}%")
    print(sep)
    print(f"\n  Caso base — costo: ${costo_base:,.0f} CLP")
    print(f"  Resultados completos: {RESULTADO_CSV}\n")


if __name__ == "__main__":
    main()
