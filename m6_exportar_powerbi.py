#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
m6_exportar_powerbi.py — Módulo 6: Exportación masiva de resultados para Power BI
Proyecto: Optimización Distribución Última Milla — Santiago, Chile
=============================================================================
Recorre todas las instancias de prueba generadas por instancias_de_prueba_ia.py,
ejecuta el pipeline completo (modelo exacto para instancias pequeñas + VNS para
todas) y exporta los resultados en archivos CSV dentro de power_bi/.

Estructura de salida:
    power_bi/
    ├── resumen_ejecutivo.csv
    ├── comparativa_antes_despues.csv
    ├── benchmark_validacion.csv          (si benchmark_cvrplib.py existe)
    ├── instancia_10/
    │   ├── rutas_detalle.csv
    │   ├── asignacion_clientes.csv
    │   ├── demanda_por_comuna.csv
    │   ├── distribucion_pedidos.csv
    │   ├── ventanas_tiempo.csv
    │   ├── convergencia_vns.csv
    │   ├── componentes_costo.csv
    │   ├── coordenadas_rutas.csv
    │   └── metadata.csv
    └── instancia_140/
        └── ...

Uso:
    python m6_exportar_powerbi.py
"""

import copy
import math
import os
import sys
import time as _time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Forzar UTF-8 en la consola de Windows para evitar UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ─── Agregar directorio raíz al path ─────────────────────────────────────────
_RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(_RAIZ))

from modulos.m2_geo import _construir_matrices_haversine
from modulos.m4_2_tw import _min_a_hora
from modulos.m4_3_soft import ParametrosSoft, ResultadoSoft
from modulos.m4_4_vns import (
    resolver_vns,
    _fo_solucion,
    _simular_ruta,
    _km_ruta,
    _carga_ruta,
)

# ─── Intentar importar modelo exacto ─────────────────────────────────────────
try:
    from modulos.m4_3_soft import resolver_cvrptw_soft
    _EXACTO_DISPONIBLE = True
except ImportError:
    _EXACTO_DISPONIBLE = False

# ─── Intentar importar benchmark CVRPLIB ─────────────────────────────────────
_BENCH_DIR = _RAIZ / "instancias_de_prueba"
_BENCHMARK_DISPONIBLE = False
parsear_vrp = None
construir_entradas_vns_bench = None
try:
    sys.path.insert(0, str(_BENCH_DIR))
    from benchmark_cvrplib import parsear_vrp, construir_entradas_vns as construir_entradas_vns_bench  # noqa
    _BENCHMARK_DISPONIBLE = True
except Exception:
    pass


# =============================================================================
# CONSTANTES Y CONFIGURACIÓN
# =============================================================================
DEPOSITO_COORDS   = (-33.4569, -70.6483)  # Estación Central, Santiago
INSTANCIAS_DIR    = _RAIZ / "instancias"
POWERBI_DIR       = _RAIZ / "power_bi"

SEED              = 42
EXACTO_UMBRAL     = 25    # n_clientes ≤ este valor → correr modelo exacto también
EXACTO_TIEMPO_LIM = 120   # segundos máximos para CBC en instancias pequeñas
BENCH_TIEMPO_LIM  = 90    # segundos máximos por instancia benchmark

COLORES_RUTAS = [
    "#2196F3", "#FF5722", "#4CAF50", "#9C27B0", "#FF9800",
    "#00BCD4", "#E91E63", "#8BC34A", "#3F51B5", "#FFC107"
]

# Parámetros base del proyecto (según supuestos capstone)
PARAMS_BASE = ParametrosSoft(
    Q                 = 750.0,       # kg — Suzuki APV
    M_veh             = 10,          # flota máxima disponible
    c_km              = 450.0,       # CLP/km
    c_fijo_vehiculo   = 65_000.0,    # CLP/vehículo/día (arriendo + conductor)
    alpha_clp_min     = 5_000 / 60,  # CLP/min de atraso por cliente
    beta_clp_min      = 5_000 / 60,  # CLP/min de exceso de jornada
    a_deposito        = 540.0,       # 09:00 en minutos desde medianoche
    b_deposito        = 1140.0,      # 19:00 en minutos desde medianoche
    T_max_min         = 600.0,       # 10 horas máximas de jornada (normativa)
    t_servicio_min    = 15.0,        # 15 min por entrega
    tiempo_limite_seg = EXACTO_TIEMPO_LIM,
)

# Opciones CSV: UTF-8 BOM para que Power BI lea bien los acentos
CSV_OPTS: Dict[str, Any] = {"index": False, "encoding": "utf-8-sig"}


# =============================================================================
# HELPERS GENERALES
# =============================================================================

def _extraer_comuna(direccion: str) -> str:
    """Extrae la comuna del formato 'Calle Número, Comuna'."""
    if not isinstance(direccion, str) or not direccion.strip():
        return "Desconocido"
    partes = [p.strip() for p in direccion.split(",")]
    return partes[-1] if len(partes) >= 2 else "Desconocido"


def _categorizar_ventana(a_i: float, b_i: float) -> str:
    """Clasifica una ventana de tiempo por período del día según su centro."""
    centro = (a_i + b_i) / 2.0
    if centro < 720:    # < 12:00
        return "mañana 09-12"
    elif centro < 900:  # < 15:00
        return "mediodía 12-15"
    elif centro < 1080: # < 18:00
        return "tarde 15-18"
    else:
        return "tarde-noche 18-19"


def _color_ruta(vehiculo_id: int) -> str:
    """Asigna un color hex al vehículo (1-indexed)."""
    return COLORES_RUTAS[(vehiculo_id - 1) % len(COLORES_RUTAS)]


def _vns_tiempo_max(n_clientes: int) -> float:
    """Tiempo máximo VNS adaptado al tamaño de la instancia."""
    if n_clientes <= 15:
        return 60.0
    elif n_clientes <= 30:
        return 120.0
    elif n_clientes <= 80:
        return 180.0
    else:
        return 300.0


# =============================================================================
# CARGA DE INSTANCIAS
# =============================================================================

def listar_instancias() -> List[Dict[str, Any]]:
    """
    Detecta todas las instancias en INSTANCIAS_DIR leyendo metadata_instancias.csv.
    Retorna lista de dicts con {inst_id, n_clientes, semilla}.
    """
    meta_path = INSTANCIAS_DIR / "metadata_instancias.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No se encontró metadata_instancias.csv en {INSTANCIAS_DIR}. "
            "Ejecuta primero instancias_de_prueba/instancias_de_prueba_ia.py"
        )
    df_meta = pd.read_csv(meta_path)
    instancias = []
    for _, row in df_meta.iterrows():
        inst_id = str(row["id"])
        # Verificar que existan los 3 CSVs necesarios
        ok = all([
            (INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv").exists(),
            (INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv").exists(),
            (INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv").exists(),
        ])
        if ok:
            instancias.append({
                "inst_id":   inst_id,
                "n_clientes": int(row.get("n_clientes", 0)),
                "semilla":    int(row.get("semilla", SEED)),
                "meta_row":   row.to_dict(),
            })
    instancias.sort(key=lambda x: x["n_clientes"])
    return instancias


def cargar_instancia(inst_id: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Carga los 3 CSVs de una instancia y retorna un DataFrame unificado + metadata.

    Columnas del DataFrame devuelto:
        numero_orden, rut, nombre_cliente, direccion,
        fecha_pedido, fecha_despacho, peso_kg, volumen_total_m3,
        latitud, longitud, ventana_inicio_min, ventana_fin_min,
        nodo_id, comuna
    """
    df_ventas  = pd.read_csv(INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv")
    df_detalle = pd.read_csv(INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv")
    df_geo     = pd.read_csv(INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv")

    # Unir por numero_orden
    df = df_ventas.merge(df_detalle, on="numero_orden", how="inner")
    df = df.merge(df_geo, on="numero_orden", how="inner")

    # Estandarizar columna de peso
    if "peso_total_kg" in df.columns and "peso_kg" not in df.columns:
        df = df.rename(columns={"peso_total_kg": "peso_kg"})

    # nodo_id secuencial: 1..n (el 0 está reservado para el depósito)
    df = df.reset_index(drop=True)
    df["nodo_id"] = range(1, len(df) + 1)

    # Extraer comuna de la dirección
    df["comuna"] = df["direccion"].apply(_extraer_comuna)

    # Metadata de la instancia
    meta: Dict[str, Any] = {"inst_id": inst_id, "n_clientes": len(df)}
    meta_path = INSTANCIAS_DIR / "metadata_instancias.csv"
    if meta_path.exists():
        df_meta = pd.read_csv(meta_path)
        fila = df_meta[df_meta["id"] == inst_id]
        if not fila.empty:
            meta.update(fila.iloc[0].to_dict())

    return df, meta


def construir_matrices(df: pd.DataFrame) -> Tuple[Dict, Dict]:
    """
    Construye matrices de distancia y tiempo con Haversine.
    nodo 0 = depósito, nodos 1..n = clientes ordenados por nodo_id.
    """
    df_s = df.sort_values("nodo_id").reset_index(drop=True)
    nodos = [DEPOSITO_COORDS] + list(zip(df_s["latitud"], df_s["longitud"]))
    return _construir_matrices_haversine(nodos)


def construir_ventanas(df: pd.DataFrame) -> Dict[int, Tuple[float, float]]:
    """Construye dict {nodo_id: (a_i, b_i)} en minutos desde medianoche."""
    return {
        int(row["nodo_id"]): (float(row["ventana_inicio_min"]), float(row["ventana_fin_min"]))
        for _, row in df.iterrows()
    }


# =============================================================================
# SIMULACIÓN DETALLADA POR RUTA
# =============================================================================

def _simular_detalle(
    secuencia: List[int],
    tiempo: Dict,
    dist: Dict,
    ventanas: Dict,
    params: ParametrosSoft,
) -> Dict[int, Dict]:
    """
    Re-simula una ruta y devuelve por nodo:
        llegada_min, inicio_servicio_min, fin_servicio_min,
        espera_min (llegó antes de a_i), atraso_min (llegó después de b_i),
        dist_desde_anterior_km.
    """
    t    = params.a_deposito
    prev = 0
    datos: Dict[int, Dict] = {}

    for nodo in secuencia:
        llegada  = t + tiempo[prev, nodo]
        dist_ant = dist[prev, nodo]
        a_i, b_i = ventanas.get(nodo, (params.a_deposito, params.b_deposito))
        espera   = max(0.0, a_i - llegada)
        inicio   = llegada + espera
        atraso   = max(0.0, inicio - b_i)
        fin      = inicio + params.t_servicio_min

        datos[nodo] = {
            "llegada_min":              round(llegada, 1),
            "inicio_servicio_min":      round(inicio, 1),
            "fin_servicio_min":         round(fin, 1),
            "espera_min":               round(espera, 1),
            "atraso_min":               round(atraso, 1),
            "dist_desde_anterior_km":   round(dist_ant, 4),
        }
        t    = fin
        prev = nodo

    return datos


# =============================================================================
# SOLUCIÓN NAIVE (para comparativa antes/después)
# =============================================================================

def solucion_naive(df: pd.DataFrame, params: ParametrosSoft) -> List[List[int]]:
    """
    Asigna clientes en orden secuencial a vehículos respetando solo la capacidad.
    Simula la operación sin ninguna optimización de ruta.
    Retorna lista de rutas (cada ruta es una lista de nodo_ids).
    """
    demandas = {int(r["nodo_id"]): float(r["peso_kg"]) for _, r in df.iterrows()}
    clientes = df.sort_values("nodo_id")["nodo_id"].astype(int).tolist()

    rutas: List[List[int]] = []
    ruta_actual: List[int] = []
    carga_actual = 0.0

    for nodo in clientes:
        d = demandas[nodo]
        if ruta_actual and carga_actual + d > params.Q + 1e-9:
            rutas.append(ruta_actual)
            ruta_actual = [nodo]
            carga_actual = d
        else:
            ruta_actual.append(nodo)
            carga_actual += d

    if ruta_actual:
        rutas.append(ruta_actual)

    return rutas


def _kpis_solucion(
    solucion: List[List[int]],
    dist: Dict,
    tiempo: Dict,
    ventanas: Dict,
    params: ParametrosSoft,
    demandas: Dict[int, float],
) -> Dict[str, Any]:
    """Calcula KPIs básicos de cualquier solución (naive o VNS)."""
    rutas_activas = [r for r in solucion if r]
    if not rutas_activas:
        return {"n_vehiculos": 0, "costo_total": 0.0, "distancia_total_km": 0.0,
                "ocupacion_promedio": 0.0, "n_violaciones": 0}

    dist_tot   = 0.0
    n_viol     = 0
    cargas_pct = []

    for ruta in rutas_activas:
        km    = _km_ruta(ruta, dist)
        carga = _carga_ruta(ruta, demandas)
        ini_dict, _, _, _ = _simular_ruta(ruta, tiempo, ventanas, params)

        dist_tot += km
        cargas_pct.append(carga / params.Q * 100)

        for nodo in ruta:
            _, b_i = ventanas.get(nodo, (params.a_deposito, params.b_deposito))
            if ini_dict.get(nodo, 0.0) > b_i + 0.01:
                n_viol += 1

    fo = _fo_solucion(rutas_activas, dist, tiempo, ventanas, params)

    return {
        "n_vehiculos":        len(rutas_activas),
        "costo_total":        round(fo, 0),
        "distancia_total_km": round(dist_tot, 3),
        "ocupacion_promedio": round(sum(cargas_pct) / len(cargas_pct), 1),
        "n_violaciones":      n_viol,
    }


# =============================================================================
# PIPELINE: EJECUTAR INSTANCIA COMPLETA
# =============================================================================

def ejecutar_instancia(
    df: pd.DataFrame,
    dist: Dict,
    tiempo: Dict,
    ventanas_tiempo: Dict,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Ejecuta el pipeline completo sobre una instancia:
    1. VNS (siempre)
    2. Modelo exacto (solo si n_clientes ≤ EXACTO_UMBRAL)
    Retorna dict con todos los resultados.
    """
    n = len(df)
    inst_id = meta["inst_id"]

    params = copy.copy(PARAMS_BASE)
    params.tiempo_limite_seg = EXACTO_TIEMPO_LIM

    demandas = {int(r["nodo_id"]): float(r["peso_kg"]) for _, r in df.iterrows()}

    # ── Solución naive ────────────────────────────────────────────────────────
    print(f"    Calculando solución naive...")
    sol_naive = solucion_naive(df, params)
    kpis_naive = _kpis_solucion(sol_naive, dist, tiempo, ventanas_tiempo, params, demandas)

    # ── VNS ───────────────────────────────────────────────────────────────────
    t_max_vns = _vns_tiempo_max(n)
    print(f"    Ejecutando VNS (t_max={t_max_vns:.0f}s, seed={SEED})...")
    t0_vns = _time.time()
    resultado_vns = resolver_vns(
        df_ordenes          = df,
        dist                = dist,
        tiempo              = tiempo,
        params              = params,
        ventanas_tiempo     = ventanas_tiempo,
        fecha_operacion     = inst_id,
        tiempo_max_seg      = t_max_vns,
        max_iter_sin_mejora = 80,
        umbral_mejora_pct   = 0.01,
        kmax                = 3,
        semilla             = SEED,
    )
    t_vns = _time.time() - t0_vns
    print(f"    VNS completado en {t_vns:.1f}s — costo: ${resultado_vns.costo_total_clp:,.0f}")

    # ── Exacto (instancias pequeñas) ──────────────────────────────────────────
    resultado_exacto: Optional[ResultadoSoft] = None
    if _EXACTO_DISPONIBLE and n <= EXACTO_UMBRAL:
        print(f"    Ejecutando modelo exacto (t_max={EXACTO_TIEMPO_LIM}s)...")
        try:
            t0_ex = _time.time()
            resultado_exacto = resolver_cvrptw_soft(
                df_ordenes      = df,
                dist            = dist,
                tiempo          = tiempo,
                params          = params,
                ventanas_tiempo = ventanas_tiempo,
                fecha_operacion = inst_id,
            )
            t_ex = _time.time() - t0_ex
            print(f"    Exacto completado en {t_ex:.1f}s — estado: {resultado_exacto.estado} "
                  f"— costo: ${resultado_exacto.costo_total_clp:,.0f}")
        except Exception as exc:
            print(f"    ⚠ Modelo exacto falló: {exc}. Usando solo VNS.")
            resultado_exacto = None

    return {
        "inst_id":        inst_id,
        "n_clientes":     n,
        "df":             df,
        "dist":           dist,
        "tiempo":         tiempo,
        "ventanas":       ventanas_tiempo,
        "demandas":       demandas,
        "params":         params,
        "meta":           meta,
        "resultado_vns":  resultado_vns,
        "resultado_exacto": resultado_exacto,
        "kpis_naive":     kpis_naive,
        "sol_naive":      sol_naive,
    }


# =============================================================================
# FUNCIONES DE EXPORTACIÓN POR CSV
# =============================================================================

def exportar_rutas_detalle(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """rutas_detalle.csv — una fila por ruta/vehículo."""
    resultado = datos["resultado_vns"]
    inst_id   = datos["inst_id"]
    params    = datos["params"]
    ventanas  = datos["ventanas"]
    dist      = datos["dist"]
    tiempo    = datos["tiempo"]

    rows = []
    for ruta in resultado.rutas:
        clientes_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        pen_late_total = sum(ruta.atraso_min.values()) * params.alpha_clp_min

        # Contar early arrivals (espera en ventana)
        det = _simular_detalle(clientes_ruta, tiempo, dist, ventanas, params)
        n_early = sum(1 for d in det.values() if d["espera_min"] > 0.01)
        n_late  = len(ruta.atraso_min)

        rows.append({
            "instancia":              inst_id,
            "vehiculo_id":            ruta.vehiculo_id,
            "n_pedidos":              len(clientes_ruta),
            "secuencia_clientes":     ";".join(str(n) for n in clientes_ruta),
            "carga_total_kg":         round(ruta.carga_kg, 2),
            "capacidad_max_kg":       params.Q,
            "ocupacion_pct":          round(ruta.carga_kg / params.Q * 100, 1),
            "distancia_km":           ruta.km_ruta,
            "tiempo_total_min":       round(ruta.tiempo_ruta_min, 1),
            "costo_ruta":             round(
                ruta.costo_km_ruta
                + params.c_fijo_vehiculo
                + pen_late_total
                + params.beta_clp_min * ruta.exceso_jornada_min, 0),
            "costo_fijo":             params.c_fijo_vehiculo,
            "costo_km":               ruta.costo_km_ruta,
            "costo_penalizacion":     round(pen_late_total, 0),
            "n_violaciones_early":    n_early,
            "n_violaciones_late":     n_late,
            "penalizacion_early_total": 0.0,   # ventana blanda: no hay penalización early
            "penalizacion_late_total":  round(pen_late_total, 0),
        })

    df = pd.DataFrame(rows)
    df.to_csv(dir_inst / "rutas_detalle.csv", **CSV_OPTS)
    return df


def exportar_asignacion_clientes(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """asignacion_clientes.csv — una fila por cliente."""
    resultado = datos["resultado_vns"]
    inst_id   = datos["inst_id"]
    df_orig   = datos["df"]
    ventanas  = datos["ventanas"]
    dist      = datos["dist"]
    tiempo    = datos["tiempo"]
    params    = datos["params"]

    # Índice rápido de datos originales por nodo_id
    info_cliente = {
        int(r["nodo_id"]): r for _, r in df_orig.iterrows()
    }

    rows = []
    for ruta in resultado.rutas:
        clientes_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        det = _simular_detalle(clientes_ruta, tiempo, dist, ventanas, params)

        for orden, nodo in enumerate(clientes_ruta, start=1):
            info = info_cliente.get(nodo, {})
            d    = det.get(nodo, {})
            a_i, b_i = ventanas.get(nodo, (params.a_deposito, params.b_deposito))

            rows.append({
                "instancia":                inst_id,
                "cliente_id":               nodo,
                "vehiculo_id":              ruta.vehiculo_id,
                "orden_visita":             orden,
                "comuna":                   info.get("comuna", ""),
                "latitud":                  info.get("latitud", ""),
                "longitud":                 info.get("longitud", ""),
                "demanda_kg":               info.get("peso_kg", 0.0),
                "ventana_inicio":           _min_a_hora(a_i),
                "ventana_fin":              _min_a_hora(b_i),
                "hora_llegada":             _min_a_hora(d.get("llegada_min", 0.0)),
                "hora_servicio_inicio":     _min_a_hora(d.get("inicio_servicio_min", 0.0)),
                "hora_servicio_fin":        _min_a_hora(d.get("fin_servicio_min", 0.0)),
                "violacion_early_min":      d.get("espera_min", 0.0),
                "violacion_late_min":       d.get("atraso_min", 0.0),
                "distancia_desde_anterior_km": d.get("dist_desde_anterior_km", 0.0),
            })

    df = pd.DataFrame(rows)
    df.to_csv(dir_inst / "asignacion_clientes.csv", **CSV_OPTS)
    return df


def exportar_coordenadas_rutas(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """coordenadas_rutas.csv — una fila por parada (para mapa Power BI)."""
    resultado = datos["resultado_vns"]
    inst_id   = datos["inst_id"]
    df_orig   = datos["df"]

    info_cliente = {
        int(r["nodo_id"]): r for _, r in df_orig.iterrows()
    }

    rows = []
    for ruta in resultado.rutas:
        color = _color_ruta(ruta.vehiculo_id)

        # Salida del depósito
        rows.append({
            "instancia":    inst_id,
            "vehiculo_id":  ruta.vehiculo_id,
            "orden_visita": 0,
            "tipo":         "deposito",
            "cliente_id":   0,
            "latitud":      DEPOSITO_COORDS[0],
            "longitud":     DEPOSITO_COORDS[1],
            "color_ruta":   color,
        })

        clientes_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        for orden, nodo in enumerate(clientes_ruta, start=1):
            info = info_cliente.get(nodo, {})
            rows.append({
                "instancia":    inst_id,
                "vehiculo_id":  ruta.vehiculo_id,
                "orden_visita": orden,
                "tipo":         "cliente",
                "cliente_id":   nodo,
                "latitud":      info.get("latitud", ""),
                "longitud":     info.get("longitud", ""),
                "color_ruta":   color,
            })

        # Retorno al depósito
        rows.append({
            "instancia":    inst_id,
            "vehiculo_id":  ruta.vehiculo_id,
            "orden_visita": len(clientes_ruta) + 1,
            "tipo":         "deposito",
            "cliente_id":   0,
            "latitud":      DEPOSITO_COORDS[0],
            "longitud":     DEPOSITO_COORDS[1],
            "color_ruta":   color,
        })

    df = pd.DataFrame(rows)
    df.to_csv(dir_inst / "coordenadas_rutas.csv", **CSV_OPTS)
    return df


def exportar_demanda_por_comuna(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """demanda_por_comuna.csv — demanda agregada por comuna."""
    df_orig = datos["df"]
    inst_id = datos["inst_id"]
    total   = df_orig["peso_kg"].sum()

    agg = (
        df_orig.groupby("comuna")
        .agg(n_pedidos=("numero_orden", "count"), demanda_total_kg=("peso_kg", "sum"))
        .reset_index()
    )
    agg["demanda_promedio_kg"] = (agg["demanda_total_kg"] / agg["n_pedidos"]).round(2)
    agg["pct_pedidos"]         = (agg["n_pedidos"] / agg["n_pedidos"].sum() * 100).round(1)
    agg.insert(0, "instancia", inst_id)
    agg = agg.sort_values("demanda_total_kg", ascending=False).reset_index(drop=True)
    agg["demanda_total_kg"]    = agg["demanda_total_kg"].round(2)

    agg.to_csv(dir_inst / "demanda_por_comuna.csv", **CSV_OPTS)
    return agg


def exportar_distribucion_pedidos(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """distribucion_pedidos.csv — histograma de pesos de pedidos."""
    df_orig = datos["df"]
    inst_id = datos["inst_id"]

    bins   = [0, 25, 50, 75, 100, 125, 150, 175, 200, float("inf")]
    labels = ["0-25", "25-50", "50-75", "75-100",
              "100-125", "125-150", "150-175", "175-200", ">200"]

    df_orig["rango_peso"] = pd.cut(
        df_orig["peso_kg"], bins=bins, labels=labels, right=False
    )
    conteo = (
        df_orig.groupby("rango_peso", observed=True)
        .size()
        .reset_index(name="n_pedidos")
    )
    conteo["pct"]     = (conteo["n_pedidos"] / conteo["n_pedidos"].sum() * 100).round(1)
    conteo.insert(0, "instancia", inst_id)
    conteo["rango_peso"] = conteo["rango_peso"].astype(str)

    conteo.to_csv(dir_inst / "distribucion_pedidos.csv", **CSV_OPTS)
    return conteo


def exportar_ventanas_tiempo(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """ventanas_tiempo.csv — distribución de tipos de ventana de tiempo."""
    df_orig = datos["df"]
    inst_id = datos["inst_id"]

    df_orig["tipo_ventana"] = df_orig.apply(
        lambda r: _categorizar_ventana(
            float(r["ventana_inicio_min"]), float(r["ventana_fin_min"])
        ),
        axis=1,
    )

    conteo = (
        df_orig.groupby("tipo_ventana")
        .size()
        .reset_index(name="n_clientes")
    )
    conteo["pct"]     = (conteo["n_clientes"] / conteo["n_clientes"].sum() * 100).round(1)
    conteo.insert(0, "instancia", inst_id)

    conteo.to_csv(dir_inst / "ventanas_tiempo.csv", **CSV_OPTS)
    return conteo


def exportar_convergencia_vns(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """convergencia_vns.csv — evolución del costo en cada iteración del VNS."""
    resultado = datos["resultado_vns"]
    inst_id   = datos["inst_id"]
    log       = resultado.log_convergencia  # lista de dicts generada en m4_4_vns.py

    if not log:
        # Sin log: crear un único registro con el resultado final
        rows = [{
            "instancia":            inst_id,
            "iteracion":            0,
            "mejor_costo":          resultado.costo_total_clp,
            "costo_actual":         resultado.costo_total_clp,
            "neighborhood":         "N/A",
            "mejora":               True,
            "tiempo_acumulado_seg": resultado.tiempo_resolucion_seg,
        }]
    else:
        rows = [{"instancia": inst_id, **entry} for entry in log]

    df = pd.DataFrame(rows)
    df.to_csv(dir_inst / "convergencia_vns.csv", **CSV_OPTS)
    return df


def exportar_componentes_costo(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """componentes_costo.csv — desglose de la función objetivo."""
    resultado = datos["resultado_vns"]
    inst_id   = datos["inst_id"]
    total     = resultado.costo_total_clp

    if total <= 0:
        total = 1.0  # evitar división por cero

    componentes = [
        ("Costo Fijo",               resultado.costo_fijo_clp),
        ("Costo Distancia",          resultado.costo_km_clp),
        ("Costo Penalización Atraso", resultado.costo_penalizacion_clp),
        ("Costo Exceso Jornada",     resultado.costo_exceso_jornada_clp),
    ]

    rows = [
        {
            "instancia":     inst_id,
            "componente":    nombre,
            "valor":         round(valor, 0),
            "pct_del_total": round(valor / total * 100, 1),
        }
        for nombre, valor in componentes
    ]

    df = pd.DataFrame(rows)
    df.to_csv(dir_inst / "componentes_costo.csv", **CSV_OPTS)
    return df


def exportar_metadata(
    datos: Dict[str, Any],
    dir_inst: Path,
) -> pd.DataFrame:
    """metadata.csv — parámetros de la instancia."""
    params  = datos["params"]
    meta    = datos["meta"]
    inst_id = datos["inst_id"]

    filas = [
        ("instancia_id",       inst_id),
        ("n_clientes",         datos["n_clientes"]),
        ("Q_kg",               params.Q),
        ("n_vehiculos_max",    params.M_veh),
        ("ventana_inicio",     _min_a_hora(params.a_deposito)),
        ("ventana_fin",        _min_a_hora(params.b_deposito)),
        ("T_max_min",          params.T_max_min),
        ("t_servicio_min",     params.t_servicio_min),
        ("costo_fijo_clp",     params.c_fijo_vehiculo),
        ("costo_km_clp",       params.c_km),
        ("alpha_early_clp_min", 0.0),
        ("alpha_late_clp_min",  round(params.alpha_clp_min, 2)),
        ("beta_exceso_clp_min", round(params.beta_clp_min, 2)),
        ("seed",               SEED),
        ("metodo_distancia",   "haversine"),
        ("deposito_lat",       DEPOSITO_COORDS[0]),
        ("deposito_lon",       DEPOSITO_COORDS[1]),
        ("tipo_ventanas",      meta.get("tipo_ventanas", "medianas")),
        ("distribucion_espacial", meta.get("distribucion_espacial", "mixta")),
        ("semilla_instancia",  meta.get("semilla", SEED)),
    ]

    df = pd.DataFrame(filas, columns=["parametro", "valor"])
    df.to_csv(dir_inst / "metadata.csv", **CSV_OPTS)
    return df


# =============================================================================
# CSV TRANSVERSALES (una fila por instancia)
# =============================================================================

def construir_fila_resumen(datos: Dict[str, Any]) -> Dict[str, Any]:
    """Construye la fila de resumen_ejecutivo.csv para una instancia."""
    resultado = datos["resultado_vns"]
    resultado_ex = datos.get("resultado_exacto")
    params    = datos["params"]
    inst_id   = datos["inst_id"]
    n         = datos["n_clientes"]
    df_orig   = datos["df"]

    carga_total = df_orig["peso_kg"].sum()

    # Tiempo de operación = tiempo hasta que el último vehículo regresa al depósito
    tiempos_retorno = [r.retorno_deposito_min for r in resultado.rutas if r.retorno_deposito_min > 0]
    tiempo_total_min = max(tiempos_retorno) - params.a_deposito if tiempos_retorno else 0.0

    # Método utilizado
    if resultado_ex and resultado_ex.estado in ("Optimal", "Feasible", "Feasible (time limit)"):
        metodo = "ambos"
        gap_pct = resultado_ex.gap_optimalidad_pct
    else:
        metodo  = "VNS"
        gap_pct = float("nan")

    return {
        "instancia":               inst_id,
        "n_clientes":              n,
        "n_vehiculos_usados":      resultado.vehiculos_usados,
        "n_vehiculos_disponibles": params.M_veh,
        "costo_total":             resultado.costo_total_clp,
        "costo_fijo_total":        resultado.costo_fijo_clp,
        "costo_km_total":          resultado.costo_km_clp,
        "costo_penalizacion_total":resultado.costo_penalizacion_clp
                                   + resultado.costo_exceso_jornada_clp,
        "distancia_total_km":      resultado.km_totales,
        "tiempo_total_min":        round(tiempo_total_min, 1),
        "carga_total_kg":          round(carga_total, 2),
        "ocupacion_promedio_pct":  resultado.carga_promedio_pct,
        "costo_por_pedido":        round(resultado.costo_total_clp / n, 0) if n > 0 else 0,
        "n_violaciones_ventana":   resultado.clientes_con_atraso,
        "metodo":                  metodo,
        "gap_exacto_pct":          gap_pct,
        "tiempo_ejecucion_seg":    resultado.tiempo_resolucion_seg,
    }


def construir_filas_comparativa(datos: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Construye filas de comparativa_antes_despues.csv para una instancia.
    Compara solución naive vs VNS.
    """
    resultado_vns = datos["resultado_vns"]
    kpis_naive    = datos["kpis_naive"]
    inst_id       = datos["inst_id"]

    metricas = [
        ("costo_total",       kpis_naive["costo_total"],
                              resultado_vns.costo_total_clp),
        ("distancia_total_km", kpis_naive["distancia_total_km"],
                               resultado_vns.km_totales),
        ("n_vehiculos",       kpis_naive["n_vehiculos"],
                              resultado_vns.vehiculos_usados),
        ("ocupacion_promedio_pct", kpis_naive["ocupacion_promedio"],
                                   resultado_vns.carga_promedio_pct),
        ("n_violaciones",     kpis_naive["n_violaciones"],
                              resultado_vns.clientes_con_atraso),
    ]

    rows = []
    for nombre, val_sin, val_con in metricas:
        if val_sin and val_sin != 0:
            ahorro_pct = round((val_sin - val_con) / abs(val_sin) * 100, 1)
        else:
            ahorro_pct = 0.0
        rows.append({
            "instancia":           inst_id,
            "metrica":             nombre,
            "valor_sin_optimizar": round(val_sin, 2) if isinstance(val_sin, float) else val_sin,
            "valor_optimizado":    round(val_con, 2) if isinstance(val_con, float) else val_con,
            "ahorro_pct":          ahorro_pct,
        })

    return rows


# =============================================================================
# BENCHMARK CVRPLIB (si disponible)
# =============================================================================

def ejecutar_benchmark() -> Optional[pd.DataFrame]:
    """
    Ejecuta el VNS sobre instancias .vrp de CVRPLIB y exporta resultados.
    Solo si benchmark_cvrplib.py está disponible.
    """
    if not _BENCHMARK_DISPONIBLE:
        return None

    vrp_files = sorted(_BENCH_DIR.glob("*.vrp"))
    if not vrp_files:
        print("  ⚠ No se encontraron archivos .vrp en instancias_de_prueba/")
        return None

    rows = []
    for vrp_path in vrp_files:
        print(f"  Benchmark: {vrp_path.name}...")
        try:
            datos_vrp = parsear_vrp(str(vrp_path))
            df_ord, dist_b, tiempo_b, params_b, vent_b = construir_entradas_vns_bench(datos_vrp)

            t0 = _time.time()
            res = resolver_vns(
                df_ordenes          = df_ord,
                dist                = dist_b,
                tiempo              = tiempo_b,
                params              = params_b,
                ventanas_tiempo     = vent_b,
                fecha_operacion     = datos_vrp["nombre"],
                tiempo_max_seg      = float(BENCH_TIEMPO_LIM),
                max_iter_sin_mejora = 40,
                umbral_mejora_pct   = 0.01,
                kmax                = 3,
                semilla             = SEED,
            )
            t_seg = _time.time() - t0

            bks     = datos_vrp.get("optimo")
            dist_vns = res.km_totales
            gap_pct  = round((dist_vns - bks) / bks * 100, 2) if bks else float("nan")

            rows.append({
                "instancia_cvrplib":  datos_vrp["nombre"],
                "n_clientes":         len(datos_vrp["clientes"]),
                "n_vehiculos":        res.vehiculos_usados,
                "bks":                bks,
                "resultado_vns":      round(dist_vns, 2),
                "gap_pct":            gap_pct,
                "tiempo_seg":         round(t_seg, 1),
                "iteraciones":        len(res.log_convergencia),
            })
            estado_gap = f"gap={gap_pct:+.2f}%" if not math.isnan(gap_pct) else "BKS desconocido"
            print(f"    ✓ dist={dist_vns:.0f} | {estado_gap} | {t_seg:.1f}s")

        except Exception as exc:
            print(f"    ⚠ Error en {vrp_path.name}: {exc}")
            rows.append({
                "instancia_cvrplib": vrp_path.stem,
                "n_clientes": 0, "n_vehiculos": 0,
                "bks": None, "resultado_vns": None,
                "gap_pct": None, "tiempo_seg": None, "iteraciones": 0,
            })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df.to_csv(POWERBI_DIR / "benchmark_validacion.csv", **CSV_OPTS)
    return df


# =============================================================================
# ORQUESTADOR PRINCIPAL
# =============================================================================

def procesar_instancia(info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Carga, resuelve y exporta todos los CSVs de una instancia.
    Retorna los datos procesados (para acumular en resumen global).
    """
    inst_id   = info["inst_id"]
    n         = info["n_clientes"]
    print(f"\n{'─'*60}")
    print(f"  Procesando instancia: {inst_id}  ({n} clientes)")

    try:
        # 1. Cargar datos
        print(f"    Cargando CSVs...")
        df, meta = cargar_instancia(inst_id)

        # 2. Matrices de distancia y tiempo
        print(f"    Construyendo matrices haversine ({n+1} nodos)...")
        dist, tiempo = construir_matrices(df)
        ventanas = construir_ventanas(df)

        # 3. Ejecutar pipeline
        datos = ejecutar_instancia(df, dist, tiempo, ventanas, meta)

        # 4. Crear carpeta de salida para esta instancia
        dir_inst = POWERBI_DIR / f"instancia_{n}"
        dir_inst.mkdir(parents=True, exist_ok=True)

        # 5. Exportar todos los CSVs
        print(f"    Exportando CSVs → {dir_inst.name}/")
        exportar_rutas_detalle(datos, dir_inst)
        exportar_asignacion_clientes(datos, dir_inst)
        exportar_coordenadas_rutas(datos, dir_inst)
        exportar_demanda_por_comuna(datos, dir_inst)
        exportar_distribucion_pedidos(datos, dir_inst)
        exportar_ventanas_tiempo(datos, dir_inst)
        exportar_convergencia_vns(datos, dir_inst)
        exportar_componentes_costo(datos, dir_inst)
        exportar_metadata(datos, dir_inst)

        print(f"    ✓ Instancia {inst_id} completada.")
        return datos

    except Exception as exc:
        import traceback
        print(f"    ✗ Error procesando {inst_id}: {exc}")
        traceback.print_exc()
        return None


def main() -> None:
    """Función principal: procesa todas las instancias y exporta archivos globales."""
    t_inicio = _time.time()
    print("=" * 60)
    print("  M6 - Exportador Power BI   |   Distribucion Ultima Milla")
    print("=" * 60)
    print(f"  Directorio instancias : {INSTANCIAS_DIR}")
    print(f"  Directorio salida     : {POWERBI_DIR}")
    print(f"  Exacto (<={EXACTO_UMBRAL} clientes): {'habilitado' if _EXACTO_DISPONIBLE else 'no disponible'}")
    print(f"  Benchmark CVRPLIB     : {'habilitado' if _BENCHMARK_DISPONIBLE else 'no disponible'}")
    print()

    # Crear directorio de salida
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)

    # Detectar instancias disponibles
    try:
        instancias = listar_instancias()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    print(f"  Instancias encontradas: {len(instancias)}")
    for info in instancias:
        print(f"    - {info['inst_id']}  ({info['n_clientes']} clientes)")
    print()

    # Procesar cada instancia
    filas_resumen      = []
    filas_comparativa  = []
    n_archivos_total   = 0

    for info in instancias:
        datos = procesar_instancia(info)
        if datos is None:
            continue

        filas_resumen.append(construir_fila_resumen(datos))
        filas_comparativa.extend(construir_filas_comparativa(datos))

        # Contar archivos generados
        dir_inst = POWERBI_DIR / f"instancia_{info['n_clientes']}"
        n_archivos_total += len(list(dir_inst.glob("*.csv")))

    # ── Exportar CSV globales ────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Exportando archivos globales...")

    if filas_resumen:
        df_res = pd.DataFrame(filas_resumen)
        df_res.to_csv(POWERBI_DIR / "resumen_ejecutivo.csv", **CSV_OPTS)
        print(f"  ✓ resumen_ejecutivo.csv  ({len(df_res)} instancias)")
        n_archivos_total += 1

    if filas_comparativa:
        df_comp = pd.DataFrame(filas_comparativa)
        df_comp.to_csv(POWERBI_DIR / "comparativa_antes_despues.csv", **CSV_OPTS)
        print(f"  ✓ comparativa_antes_despues.csv  ({len(df_comp)} filas)")
        n_archivos_total += 1

    # ── Benchmark CVRPLIB ────────────────────────────────────────────────────
    if _BENCHMARK_DISPONIBLE:
        print("\n  Ejecutando benchmark CVRPLIB...")
        df_bench = ejecutar_benchmark()
        if df_bench is not None:
            print(f"  ✓ benchmark_validacion.csv  ({len(df_bench)} instancias)")
            n_archivos_total += 1

    # ── Resumen final ────────────────────────────────────────────────────────
    t_total = _time.time() - t_inicio

    # Calcular tamaño total de la carpeta
    tamanio_bytes = sum(
        f.stat().st_size
        for f in POWERBI_DIR.rglob("*.csv")
    )
    tamanio_mb = tamanio_bytes / (1024 * 1024)

    print(f"\n{'='*60}")
    print(f"  Exportación completada en {t_total:.1f}s")
    print(f"  Instancias procesadas : {len(filas_resumen)}/{len(instancias)}")
    print(f"  Archivos CSV generados: {n_archivos_total}")
    print(f"  Tamaño carpeta power_bi: {tamanio_mb:.2f} MB")
    print(f"  Salida en: {POWERBI_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
