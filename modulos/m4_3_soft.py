# =============================================================================
# MÓDULO 4.3 — CVRPTW con ventanas BLANDAS + costo fijo de flota (PuLP / CBC)
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Formulación — sección 5.3 del capstone.
#
# DIFERENCIA CLAVE respecto a m4_2_tw.py (ventanas duras):
#   m4_2_tw  → superar una ventana hace la solución INFACTIBLE (restricción dura)
#   m4_3_soft → superar una ventana genera una PENALIZACIÓN en la FO (restricción blanda)
#               El modelo puede entregar fuera de ventana, pero paga un costo.
#
# Variables adicionales respecto al CVRPTW duro:
#   y[k]    ∈ {0,1}  — activación del vehículo k   (vuelve a aparecer)
#   τ[i,k]  ≥ 0      — atraso respecto al cierre bᵢ (minutos)
#   δ[k]    ≥ 0      — exceso de jornada del conductor k (minutos)
#   w_ret[k]≥ 0      — instante de retorno al depósito del vehículo k
#
# Función objetivo:
#   Min Z = c_km · Σk Σ(i,j) dij·xijk
#          + c_f  · Σk yk
#          + Σk Σi αi · τik
#          + β   · Σk δk
#
# Restricciones:
#   R1, R2, R6, R7 — igual al CVRP base
#   R3', R4', R5'  — capacidad y depósito condicionadas a y[k]
#   R9             — consistencia temporal (igual que CVRPTW duro)
#   R10'           — apertura de ventana solo si el cliente es visitado
#   R11'           — atraso = max(0, w[i,k] - b_i)  →  τ[i,k] ≥ w[i,k] - b_i
#   R12            — exceso de jornada δ[k] ≥ (w_ret[k] - w[0,k]) - T_max
#   R13            — dominio de variables adicionales
#
# Unidades de tiempo: minutos desde medianoche.
# =============================================================================

import logging
import sys
import time as _time
from dataclasses import dataclass, field
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import pandas as pd
import pulp

from modulos.m4_1_exacto import ParametrosCVRP, RutaVehiculo, _reconstruir_ruta
from modulos.m4_2_tw import ParametrosCVRPTW, _min_a_hora

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M4.3-Soft] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# PARÁMETROS
# =============================================================================

@dataclass
class ParametrosSoft(ParametrosCVRPTW):
    """
    Extiende ParametrosCVRPTW con los parámetros de ventanas blandas y flota flexible.
    """
    # --- Costo fijo por vehículo (vuelve y[k]) ---
    c_fijo_vehiculo: float = 65_000.0   # CLP/vehículo/día (arriendo + conductor)

    # --- Penalización por atraso en entrega (α) ---
    # Por defecto: $5.000 CLP/hora → $83.33 CLP/min
    alpha_clp_min: float = 5_000 / 60   # CLP por minuto de atraso por cliente

    # --- Penalización por exceso de jornada del conductor (β) ---
    # Misma tasa que α por defecto (puede diferenciarse)
    beta_clp_min: float = 5_000 / 60    # CLP por minuto de exceso de jornada

    # --- Jornada máxima del conductor ---
    T_max_min: float = 600.0            # 10 horas en minutos (normativa chilena)


# =============================================================================
# RESULTADO
# =============================================================================

@dataclass
class RutaSoft(RutaVehiculo):
    """Extiende RutaVehiculo con horarios, atrasos y exceso de jornada."""
    inicio_servicio: dict  = field(default_factory=dict)   # {nodo_id: min desde medianoche}
    atraso_min: dict       = field(default_factory=dict)   # {nodo_id: minutos de atraso}
    retorno_deposito_min: float = 0.0                      # instante de retorno al depósito
    exceso_jornada_min: float   = 0.0                      # δ[k] en minutos

    def hora_str(self, nodo_id: int) -> str:
        mins = self.inicio_servicio.get(nodo_id)
        if mins is None:
            return "--:--"
        return _min_a_hora(mins)


@dataclass
class ResultadoSoft:
    estado: str
    rutas: list[RutaSoft]           = field(default_factory=list)

    # KPIs
    costo_total_clp: float          = 0.0
    costo_km_clp: float             = 0.0
    costo_fijo_clp: float           = 0.0
    costo_penalizacion_clp: float   = 0.0
    costo_exceso_jornada_clp: float = 0.0
    km_totales: float               = 0.0
    vehiculos_usados: int           = 0
    clientes_atendidos: int         = 0
    clientes_con_atraso: int        = 0
    carga_promedio_pct: float       = 0.0
    tiempo_resolucion_seg: float    = 0.0
    gap_optimalidad_pct: float      = 0.0   # 0 → óptimo confirmado; >0 → CBC paró antes
    lower_bound_clp: float          = 0.0   # Lower bound del solver (cota inferior MIP)

    parametros: ParametrosSoft      = None
    fecha_operacion: str            = ""
    log_convergencia: list          = field(default_factory=list)  # historial iteraciones VNS


# =============================================================================
# CONSTRUCCIÓN DEL MODELO
# =============================================================================

def _construir_modelo_soft(
    N: list[int],
    C: list[int],
    K: list[int],
    d: dict,
    t: dict,
    demanda: dict,
    ventanas: dict,        # {nodo_id: (a_i, b_i)} en minutos desde medianoche
    params: ParametrosSoft,
) -> tuple[pulp.LpProblem, dict, dict, dict, dict, dict, dict]:
    """
    Construye el modelo PuLP para CVRPTW con ventanas blandas.

    Retorna (prob, x, u, y, w, tau, delta, w_ret)
    """
    prob = pulp.LpProblem("CVRPTW_Soft", pulp.LpMinimize)
    M    = params.M_tiempo

    # -------------------------------------------------------------------------
    # Variables de decisión
    # -------------------------------------------------------------------------

    # x[i,j,k] ∈ {0,1}
    x = pulp.LpVariable.dicts(
        "x",
        [(i, j, k) for i in N for j in N for k in K if i != j],
        cat="Binary",
    )

    # u[i,k] ≥ 0  — carga acumulada MTZ (R6, R7)
    u = pulp.LpVariable.dicts(
        "u",
        [(i, k) for i in C for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # y[k] ∈ {0,1}  — activación del vehículo k
    y = pulp.LpVariable.dicts("y", K, cat="Binary")

    # w[i,k] ≥ 0  — instante de inicio de servicio en nodo i por vehículo k
    w = pulp.LpVariable.dicts(
        "w",
        [(i, k) for i in N for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # τ[i,k] ≥ 0  — atraso respecto al cierre de ventana del cliente i
    tau = pulp.LpVariable.dicts(
        "tau",
        [(i, k) for i in C for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # δ[k] ≥ 0  — exceso de jornada del conductor k
    delta = pulp.LpVariable.dicts("delta", K, lowBound=0, cat="Continuous")

    # w_ret[k] ≥ 0  — instante de retorno al depósito del vehículo k
    w_ret = pulp.LpVariable.dicts("w_ret", K, lowBound=0, cat="Continuous")

    # -------------------------------------------------------------------------
    # Función objetivo
    # Min Z = c_km·Σ dij·xijk + c_f·Σ yk + Σ αi·τik + β·Σ δk
    # -------------------------------------------------------------------------
    prob += (
        pulp.lpSum(params.c_km * d[i, j] * x[i, j, k]
                   for i in N for j in N for k in K if i != j)
        + pulp.lpSum(params.c_fijo_vehiculo * y[k] for k in K)
        + pulp.lpSum(params.alpha_clp_min * tau[i, k] for i in C for k in K)
        + pulp.lpSum(params.beta_clp_min  * delta[k]  for k in K)
    ), "FO_Costo_Total"

    # -------------------------------------------------------------------------
    # R1 — Cada cliente visitado exactamente una vez
    # -------------------------------------------------------------------------
    for i in C:
        prob += (
            pulp.lpSum(x[i, j, k] for j in N for k in K if i != j) == 1,
            f"R1_{i}",
        )

    # -------------------------------------------------------------------------
    # R2 — Conservación de flujo
    # -------------------------------------------------------------------------
    for h in C:
        for k in K:
            prob += (
                pulp.lpSum(x[i, h, k] for i in N if i != h)
                == pulp.lpSum(x[h, j, k] for j in N if j != h),
                f"R2_{h}_v{k}",
            )

    # -------------------------------------------------------------------------
    # R3' — Capacidad condicionada a y[k]
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(demanda[i] * x[i, j, k] for i in C for j in N if i != j)
            <= params.Q * y[k],
            f"R3p_v{k}",
        )

    # -------------------------------------------------------------------------
    # R4' — Salida del depósito condicionada a y[k]
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[0, j, k] for j in C) == y[k],
            f"R4p_v{k}",
        )

    # -------------------------------------------------------------------------
    # R5' — Retorno al depósito condicionado a y[k]
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[i, 0, k] for i in C) == y[k],
            f"R5p_v{k}",
        )

    # -------------------------------------------------------------------------
    # R6 — MTZ (igual al CVRP base)
    # -------------------------------------------------------------------------
    for i in C:
        for j in C:
            if i != j:
                for k in K:
                    prob += (
                        u[i, k] - u[j, k] + params.Q * x[i, j, k]
                        <= params.Q - demanda[j],
                        f"R6_{i}_{j}_v{k}",
                    )

    # -------------------------------------------------------------------------
    # R7 — Cotas de carga acumulada
    # -------------------------------------------------------------------------
    for i in C:
        for k in K:
            prob += (u[i, k] >= demanda[i], f"R7_lb_{i}_v{k}")
            prob += (u[i, k] <= params.Q,   f"R7_ub_{i}_v{k}")

    # -------------------------------------------------------------------------
    # R9 — Consistencia temporal (igual que CVRPTW duro)
    # wjk ≥ wik + si + tij - M·(1 - xijk)   ∀i∈N, j∈N₀, i≠j, k∈K
    # -------------------------------------------------------------------------
    for i in N:
        for j in C:
            if i != j:
                s_i = params.t_servicio_min if i != 0 else 0.0
                for k in K:
                    prob += (
                        w[j, k] >= w[i, k] + s_i + t[i, j]
                        - M * (1 - x[i, j, k]),
                        f"R9_{i}_{j}_v{k}",
                    )

    # -------------------------------------------------------------------------
    # R10' — Apertura de ventana solo si el cliente es visitado
    # w[i,k] ≥ a_i · Σj x[i,j,k]   ∀i∈N₀, k∈K
    # -------------------------------------------------------------------------
    for i in C:
        a_i = ventanas[i][0]
        for k in K:
            prob += (
                w[i, k] >= a_i * pulp.lpSum(x[i, j, k] for j in N if j != i),
                f"R10p_{i}_v{k}",
            )

    # Ventana del depósito (apertura y cierre fijos para todos los vehículos)
    for k in K:
        prob += (w[0, k] >= params.a_deposito, f"R10p_dep_v{k}")
        prob += (w[0, k] <= params.b_deposito, f"R11_dep_v{k}")

    # -------------------------------------------------------------------------
    # R11' — Atraso: τ[i,k] ≥ w[i,k] - b_i  (ventana blanda)
    # τ[i,k] ≥ 0 ya definido como lowBound=0
    # -------------------------------------------------------------------------
    for i in C:
        b_i = ventanas[i][1]
        for k in K:
            prob += (
                tau[i, k] >= w[i, k] - b_i,
                f"R11p_{i}_v{k}",
            )

    # -------------------------------------------------------------------------
    # Retorno al depósito: w_ret[k] ≥ w[i,k] + s_i + t[i,0] - M·(1 - x[i,0,k])
    # ∀i∈C, k∈K  (propagación de R9 para el arco de retorno al depósito)
    # -------------------------------------------------------------------------
    for i in C:
        for k in K:
            prob += (
                w_ret[k] >= w[i, k] + params.t_servicio_min + t[i, 0]
                - M * (1 - x[i, 0, k]),
                f"R_ret_{i}_v{k}",
            )

    # -------------------------------------------------------------------------
    # R12 — Exceso de jornada
    # δ[k] ≥ (w_ret[k] - w[0,k]) - T_max
    # δ[k] ≥ 0 ya definido como lowBound=0
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            delta[k] >= w_ret[k] - w[0, k] - params.T_max_min,
            f"R12_v{k}",
        )

    return prob, x, u, y, w, tau, delta, w_ret


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def resolver_cvrptw_soft(
    df_ordenes: pd.DataFrame,
    dist: dict,
    tiempo: dict,
    params: ParametrosSoft | None = None,
    ventanas_tiempo: dict | None = None,
    fecha_operacion: str = "",
) -> ResultadoSoft:
    """
    Resuelve el CVRPTW con ventanas blandas y flota flexible.

    Parámetros
    ----------
    df_ordenes      : DataFrame de M3
    dist            : dict {(i,j): km}
    tiempo          : dict {(i,j): min}
    params          : ParametrosSoft. Si es None usa valores del capstone.
    ventanas_tiempo : dict {nodo_id: (a_i, b_i)} en minutos desde medianoche.
    fecha_operacion : 'YYYY-MM-DD'

    Retorna
    -------
    ResultadoSoft con rutas, horarios, atrasos y exceso de jornada.
    """
    if params is None:
        params = ParametrosSoft()

    t0 = _time.time()

    # -------------------------------------------------------------------------
    # 1. Preparar conjuntos
    # -------------------------------------------------------------------------
    df = df_ordenes[df_ordenes["nodo_id"].notna()].copy()
    df["nodo_id"] = df["nodo_id"].astype(int)

    if df.empty:
        logger.error("No hay ordenes con nodo_id. Revisa M2.")
        return ResultadoSoft(estado="Error", parametros=params)

    clientes_nodos = sorted(df["nodo_id"].tolist())
    N = [0] + clientes_nodos
    C = clientes_nodos

    demanda = {0: 0.0}
    orden_por_nodo = {}
    for _, row in df.iterrows():
        nid = int(row["nodo_id"])
        demanda[nid]        = float(row["peso_kg"])
        orden_por_nodo[nid] = str(row["numero_orden"])

    demanda_total = sum(demanda[i] for i in C)

    # Con y[k] el número de vehículos es M_veh (el modelo decide cuántos usar)
    K = list(range(1, params.M_veh + 1))

    logger.info(
        f"Instancia Soft-TW: {len(C)} clientes | "
        f"Demanda: {demanda_total:.1f} kg | "
        f"K max = {params.M_veh} | "
        f"Ventana: {_min_a_hora(params.a_deposito)}-{_min_a_hora(params.b_deposito)}"
    )

    # -------------------------------------------------------------------------
    # 2. Ventanas de tiempo
    # -------------------------------------------------------------------------
    ventanas = {0: (params.a_deposito, params.b_deposito)}
    for nid in C:
        ventanas[nid] = (params.a_deposito, params.b_deposito)
    if ventanas_tiempo:
        for nid, (a, b) in ventanas_tiempo.items():
            if nid in ventanas:
                ventanas[nid] = (float(a), float(b))

    # -------------------------------------------------------------------------
    # 3. Construir y resolver modelo
    # -------------------------------------------------------------------------
    logger.info("Construyendo modelo CVRPTW-Soft...")
    prob, x, u, y, w, tau, delta, w_ret = _construir_modelo_soft(
        N, C, K, dist, tiempo, demanda, ventanas, params
    )

    logger.info(
        f"Modelo: {len(prob.variables())} variables, "
        f"{len(prob.constraints)} restricciones"
    )
    logger.info(f"Resolviendo con CBC (limite {params.tiempo_limite_seg}s)...")

    solver = pulp.PULP_CBC_CMD(msg=1, timeLimit=params.tiempo_limite_seg)
    prob.solve(solver)

    t_resolucion = _time.time() - t0

    # ------------------------------------------------------------------
    # Detectar estado real del solver.
    # PULP_CBC_CMD ejecuta CBC como subproceso — no hay .solverModel ni
    # acceso al bestBound. La única señal confiable es el tiempo:
    # si prob.status==1 Y se consumió >= 90% del límite → paró por tiempo.
    # ------------------------------------------------------------------
    if prob.status == 1 and t_resolucion >= params.tiempo_limite_seg * 0.90:
        estado_real = "Feasible (time limit)"
    elif prob.status == 1:
        estado_real = "Optimal"
    elif prob.status == -1:
        estado_real = "Infeasible"
    elif prob.status == 0:
        estado_real = "Not Solved"
    else:
        estado_real = pulp.LpStatus.get(prob.status, f"Unknown({prob.status})")

    gap_solver_pct = 0.0   # no extraíble de PULP_CBC_CMD
    lower_bound    = 0.0

    logger.info(f"Estado CBC: {estado_real} | Tiempo: {t_resolucion:.1f}s")
    if estado_real == "Feasible (time limit)":
        logger.warning("CBC paro por limite de tiempo. La solucion es factible pero puede no ser optima global.")

    if prob.status != 1:
        return ResultadoSoft(
            estado=estado_real,
            tiempo_resolucion_seg=t_resolucion,
            parametros=params,
            fecha_operacion=fecha_operacion,
        )

    # -------------------------------------------------------------------------
    # 4. Extraer solución
    # -------------------------------------------------------------------------
    rutas                = []
    km_totales           = 0.0
    costo_km_total       = 0.0
    costo_fijo_total     = 0.0
    costo_penal_total    = 0.0
    costo_jornada_total  = 0.0
    cargas_pct           = []
    vehiculos_usados     = 0
    clientes_con_atraso  = 0

    for k in K:
        val_y = pulp.value(y[k])
        if val_y is None or val_y < 0.5:
            continue

        vehiculos_usados += 1
        costo_fijo_total += params.c_fijo_vehiculo

        secuencia    = _reconstruir_ruta(0, N, k, x)
        clientes_ruta = [nid for nid in secuencia if nid != 0]

        ordenes_ruta = [
            orden_por_nodo[nid] for nid in clientes_ruta if nid in orden_por_nodo
        ]

        km_ruta     = sum(dist[secuencia[i], secuencia[i+1]] for i in range(len(secuencia)-1))
        carga_ruta  = sum(demanda.get(nid, 0) for nid in clientes_ruta)
        t_viaje_min = sum(tiempo[secuencia[i], secuencia[i+1]] for i in range(len(secuencia)-1))
        t_servicio  = params.t_servicio_min * len(clientes_ruta)
        t_total_min = t_viaje_min + t_servicio

        costo_km_ruta   = params.c_km * km_ruta
        km_totales     += km_ruta
        costo_km_total += costo_km_ruta
        cargas_pct.append(carga_ruta / params.Q * 100)

        # Horarios y atrasos
        inicio_servicio = {}
        atraso_min_dict = {}
        costo_penal_ruta = 0.0

        for nid in clientes_ruta:
            val_w   = pulp.value(w[nid, k])
            val_tau = pulp.value(tau[nid, k])
            if val_w is not None:
                inicio_servicio[nid] = round(val_w, 1)
            if val_tau is not None and val_tau > 0.01:
                atraso_min_dict[nid] = round(val_tau, 1)
                costo_penal_ruta += params.alpha_clp_min * val_tau
                clientes_con_atraso += 1

        costo_penal_total += costo_penal_ruta

        # Exceso de jornada
        val_ret   = pulp.value(w_ret[k])
        val_dep   = pulp.value(w[0, k])
        val_delta = pulp.value(delta[k])

        exceso_jornada = round(val_delta, 1) if val_delta is not None and val_delta > 0.01 else 0.0
        retorno_min    = round(val_ret, 1)   if val_ret is not None else 0.0

        if exceso_jornada > 0:
            costo_jornada_total += params.beta_clp_min * exceso_jornada
            logger.warning(
                f"Vehiculo {k}: exceso de jornada {exceso_jornada:.0f} min "
                f"({exceso_jornada/60:.1f}h extra)."
            )

        rutas.append(RutaSoft(
            vehiculo_id           = k,
            secuencia_nodos       = secuencia,
            secuencia_ordenes     = ordenes_ruta,
            km_ruta               = round(km_ruta, 3),
            carga_kg              = round(carga_ruta, 3),
            tiempo_ruta_min       = round(t_total_min, 1),
            costo_km_ruta         = round(costo_km_ruta, 0),
            inicio_servicio       = inicio_servicio,
            atraso_min            = atraso_min_dict,
            retorno_deposito_min  = retorno_min,
            exceso_jornada_min    = exceso_jornada,
        ))

    costo_total = costo_km_total + costo_fijo_total + costo_penal_total + costo_jornada_total

    resultado = ResultadoSoft(
        estado                   = estado_real,
        rutas                    = rutas,
        costo_total_clp          = round(costo_total, 0),
        costo_km_clp             = round(costo_km_total, 0),
        costo_fijo_clp           = round(costo_fijo_total, 0),
        costo_penalizacion_clp   = round(costo_penal_total, 0),
        costo_exceso_jornada_clp = round(costo_jornada_total, 0),
        km_totales               = round(km_totales, 3),
        vehiculos_usados         = vehiculos_usados,
        clientes_atendidos       = len(C),
        clientes_con_atraso      = clientes_con_atraso,
        carga_promedio_pct       = round(sum(cargas_pct)/len(cargas_pct), 1) if cargas_pct else 0.0,
        tiempo_resolucion_seg    = round(t_resolucion, 1),
        gap_optimalidad_pct      = round(gap_solver_pct, 2),
        lower_bound_clp          = round(lower_bound, 0),
        parametros               = params,
        fecha_operacion          = fecha_operacion,
    )

    _imprimir_resultado(resultado)
    return resultado


# =============================================================================
# UTILIDADES
# =============================================================================

def _imprimir_resultado(resultado: ResultadoSoft) -> None:
    sep = "=" * 60
    logger.info(sep)
    logger.info(f"RESULTADO CVRPTW-SOFT — {resultado.fecha_operacion}")
    logger.info(f"Estado                 : {resultado.estado}")
    if resultado.gap_optimalidad_pct > 0.01:
        logger.info(
            f"  Gap optimalidad CBC  : {resultado.gap_optimalidad_pct:.1f}%  "
            f"(lower bound: ${resultado.lower_bound_clp:,.0f} CLP)"
        )
        logger.info(
            "  NOTA: CBC paro por limite de tiempo. "
            "La solucion es factible pero puede no ser optima global."
        )
    logger.info(f"Costo total            : ${resultado.costo_total_clp:,.0f} CLP")
    logger.info(f"  Costo km             : ${resultado.costo_km_clp:,.0f}")
    logger.info(f"  Costo fijo flota     : ${resultado.costo_fijo_clp:,.0f}")
    logger.info(f"  Penalizacion atraso  : ${resultado.costo_penalizacion_clp:,.0f}")
    logger.info(f"  Penalizacion jornada : ${resultado.costo_exceso_jornada_clp:,.0f}")
    logger.info(f"Km totales             : {resultado.km_totales:.2f} km")
    logger.info(f"Vehiculos usados       : {resultado.vehiculos_usados} de {resultado.parametros.M_veh}")
    logger.info(f"Clientes               : {resultado.clientes_atendidos}")
    logger.info(f"Clientes con atraso    : {resultado.clientes_con_atraso}")
    logger.info(f"Carga promedio         : {resultado.carga_promedio_pct:.1f}%")
    logger.info(f"Tiempo solver          : {resultado.tiempo_resolucion_seg:.1f}s")
    logger.info(sep)
    for ruta in resultado.rutas:
        nodos_str = " -> ".join("DEP" if n==0 else f"C{n}" for n in ruta.secuencia_nodos)
        logger.info(f"  V{ruta.vehiculo_id}: {nodos_str}  [{ruta.km_ruta:.1f}km | {ruta.carga_kg:.0f}kg]")
        for nid in ruta.secuencia_nodos:
            if nid == 0:
                continue
            hora   = ruta.hora_str(nid)
            atraso = ruta.atraso_min.get(nid, 0)
            sufijo = f"  ** ATRASO {atraso:.0f} min **" if atraso > 0 else ""
            logger.info(f"           C{nid}: {hora}{sufijo}")
        if ruta.exceso_jornada_min > 0:
            logger.info(
                f"           Retorno: {_min_a_hora(ruta.retorno_deposito_min)} "
                f"| Exceso jornada: {ruta.exceso_jornada_min:.0f} min"
            )


def resultado_a_dataframe(resultado: ResultadoSoft, df_ordenes: pd.DataFrame) -> pd.DataFrame:
    """DataFrame plano para M5."""
    filas = []
    for ruta in resultado.rutas:
        clientes_en_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        for pos, nodo_id in enumerate(clientes_en_ruta, start=1):
            fila_orden = df_ordenes[df_ordenes["nodo_id"] == nodo_id]
            if fila_orden.empty:
                continue
            row    = fila_orden.iloc[0]
            inicio = ruta.inicio_servicio.get(nodo_id)
            atraso = ruta.atraso_min.get(nodo_id, 0)
            filas.append({
                "fecha_operacion":       resultado.fecha_operacion,
                "vehiculo_id":           ruta.vehiculo_id,
                "posicion_ruta":         pos,
                "numero_orden":          row["numero_orden"],
                "nodo_id":               nodo_id,
                "nombre_cliente":        row.get("nombre_cliente", ""),
                "direccion":             row.get("direccion", ""),
                "peso_kg":               row.get("peso_kg", 0),
                "nivel_prioridad":       row.get("nivel_prioridad", 0),
                "inicio_servicio_min":   inicio,
                "inicio_servicio_hora":  _min_a_hora(inicio) if inicio else "--:--",
                "atraso_min":            atraso,
                "exceso_jornada_min":    ruta.exceso_jornada_min,
                "km_ruta":               ruta.km_ruta,
                "carga_ruta_kg":         ruta.carga_kg,
                "tiempo_ruta_min":       ruta.tiempo_ruta_min,
            })
    return pd.DataFrame(filas)


# =============================================================================
# EJECUCIÓN DIRECTA (demo)
# =============================================================================

if __name__ == "__main__":
    from modulos.m1_ingesta import cargar_ordenes_del_dia
    from modulos.m2_geo import geocodificar_ordenes, _construir_matrices_haversine, DEPOSITO_DEFAULT
    from modulos.m3_prioridad import procesar_prioridades

    fecha = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    sep = "=" * 60

    print(f"\n{sep}")
    print(f"  MODULO 4.3 — CVRPTW Ventanas Blandas (PuLP/CBC)")
    print(f"  Fecha: {fecha}")
    print(f"{sep}\n")

    print("Cargando datos (M1)...")
    df_ordenes = cargar_ordenes_del_dia(fecha)
    if df_ordenes.empty:
        print(f"Sin ordenes para {fecha}."); sys.exit(0)

    print(f"Geocodificando {len(df_ordenes)} ordenes (M2)...")
    df_geo = geocodificar_ordenes(df_ordenes)
    df_geo = df_geo[df_geo["lat"].notna()].reset_index(drop=True)
    df_geo["nodo_id"] = range(1, len(df_geo) + 1)
    nodos = [DEPOSITO_DEFAULT] + list(zip(df_geo["lat"], df_geo["lon"]))
    dist, tiempo = _construir_matrices_haversine(nodos)

    print("Asignando prioridades (M3)...")
    df_prio, _ = procesar_prioridades(df_geo, fecha_operacion=fecha)

    params = ParametrosSoft()
    print(f"\nParametros del modelo:")
    print(f"  Capacidad vehiculo : {params.Q} kg")
    print(f"  c_km               : ${params.c_km} CLP/km")
    print(f"  c_fijo_vehiculo    : ${params.c_fijo_vehiculo:,.0f} CLP/dia")
    print(f"  T_max              : {params.T_max_min:.0f} min ({params.T_max_min/60:.0f}h)")
    print(f"  alpha              : ${params.alpha_clp_min:.2f} CLP/min atraso")
    print(f"  beta               : ${params.beta_clp_min:.2f} CLP/min exceso jornada")
    print(f"  Ventana            : {_min_a_hora(params.a_deposito)}-{_min_a_hora(params.b_deposito)}")
    print(f"  Max vehiculos      : {params.M_veh}")
    print(f"  Limite solver      : {params.tiempo_limite_seg}s\n")

    resultado = resolver_cvrptw_soft(df_prio, dist, tiempo, params, fecha_operacion=fecha)

    if resultado.estado.startswith(("Optimal", "Feasible")):
        print(f"\n{sep}")
        print(f"  RESUMEN DE RUTAS")
        print(f"{sep}")
        for ruta in resultado.rutas:
            print(f"\n  Vehiculo {ruta.vehiculo_id}:")
            print(f"    Ruta   : {' -> '.join('DEP' if n==0 else f'C{n}' for n in ruta.secuencia_nodos)}")
            print(f"    Km     : {ruta.km_ruta:.2f} km")
            print(f"    Carga  : {ruta.carga_kg:.1f} kg ({ruta.carga_kg/params.Q*100:.1f}%)")
            print(f"    Tiempo : {ruta.tiempo_ruta_min:.0f} min")
            print(f"    Horarios:")
            for nid in ruta.secuencia_nodos:
                if nid == 0: continue
                a = ruta.atraso_min.get(nid, 0)
                sufijo = f"  [ATRASO {a:.0f} min]" if a > 0 else ""
                print(f"      C{nid:2d}: {ruta.hora_str(nid)}{sufijo}")
            if ruta.exceso_jornada_min > 0:
                print(f"    Retorno : {_min_a_hora(ruta.retorno_deposito_min)}")
                print(f"    Exceso  : {ruta.exceso_jornada_min:.0f} min extra")

        print(f"\n{sep}")
        print(f"  KPIs GLOBALES")
        print(f"  Costo total          : ${resultado.costo_total_clp:,.0f} CLP")
        print(f"    Costo km           : ${resultado.costo_km_clp:,.0f}")
        print(f"    Costo fijo flota   : ${resultado.costo_fijo_clp:,.0f}")
        print(f"    Penalizacion atraso: ${resultado.costo_penalizacion_clp:,.0f}")
        print(f"    Penalizacion jornad: ${resultado.costo_exceso_jornada_clp:,.0f}")
        print(f"  Km totales           : {resultado.km_totales:.2f} km")
        print(f"  Vehiculos usados     : {resultado.vehiculos_usados} de {params.M_veh}")
        print(f"  Clientes             : {resultado.clientes_atendidos}")
        print(f"  Con atraso           : {resultado.clientes_con_atraso}")
        print(f"  Carga promedio       : {resultado.carga_promedio_pct:.1f}%")
        print(f"  Tiempo solver        : {resultado.tiempo_resolucion_seg:.1f}s")
        print(f"{sep}\n")
    else:
        print(f"\nSolucion no encontrada. Estado: {resultado.estado}\n")
