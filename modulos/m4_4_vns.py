# =============================================================================
# MÓDULO 4.4 — Metaheurística VNS (Variable Neighborhood Search) CVRPTW-Soft
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Algoritmo: Variable Neighborhood Search con VND como búsqueda local
#            (Hansen & Mladenović, 2001 / Mladenović & Hansen, 1997)
#
# FUNCIÓN OBJETIVO COMPLETA (idéntica a m4_3_soft.py):
#   Min Z = c_km  · Σ dij · xijk          (costo por km)
#          + c_f  · Σ yk                   (costo fijo por vehículo usado)
#          + α    · Σ τik                  (penalización por atraso, min/cliente)
#          + β    · Σ δk                   (penalización por exceso de jornada)
#
# Tres vecindades (kmax=3):
#   N1 — 2-opt intra-ruta   : invierte un segmento dentro de una ruta
#   N2 — Or-opt (reloc 1)   : reubica 1 nodo intra o inter-ruta
#   N3 — Intercambio inter   : intercambia un nodo entre dos rutas distintas
#
# Ciclo VNS por iteración:
#   1. Agitación  : k movimientos aleatorios en vecindad Nk (k aumenta = más agresivo)
#   2. Búsqueda   : VND(N1→N2→N3) hasta óptimo local
#   3. Cambio     : si mejora → k=1; si no → k=k+1
#
# Interfaz compatible con m4_3_soft.py:
#   Entrada : df_ordenes (M3), dist {(i,j):km}, tiempo {(i,j):min},
#             ventanas_tiempo {nodo_id:(a,b)}, ParametrosSoft
#   Salida  : ResultadoSoft — misma estructura que el modelo exacto soft
# =============================================================================

import logging
import math
import random
import sys
import time as _time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from modulos.m4_2_tw import _min_a_hora
from modulos.m4_3_soft import ParametrosSoft, RutaSoft, ResultadoSoft

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="[M4.4-VNS] %(levelname)s: %(message)s"
)


# =============================================================================
# REPRESENTACIÓN INTERNA
# =============================================================================
# Solución = list[list[int]]
#   Cada sublista es una ruta de clientes SIN depósito.
#   El depósito (nodo 0) es implícito al inicio y fin de cada ruta.
#   Ejemplo: [[3, 1, 5], [2, 4]]
# =============================================================================


# =============================================================================
# HELPERS DE DISTANCIA, CARGA Y FUNCIÓN OBJETIVO
# =============================================================================

def _km_ruta(ruta: list[int], dist: dict) -> float:
    """Kilómetros totales de una ruta (depósito→clientes→depósito)."""
    if not ruta:
        return 0.0
    c = dist[0, ruta[0]]
    for i in range(len(ruta) - 1):
        c += dist[ruta[i], ruta[i + 1]]
    c += dist[ruta[-1], 0]
    return c


def _carga_ruta(ruta: list[int], demanda: dict) -> float:
    """Carga total (kg) de una ruta."""
    return sum(demanda.get(n, 0.0) for n in ruta)


def _simular_ruta(
    ruta: list[int],
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
) -> tuple[dict, float, float, float]:
    """
    Simula la ejecución temporal de una ruta.

    Respeta la apertura de ventana (el vehículo espera si llega antes de a_i).
    Calcula atraso respecto al cierre b_i (ventana blanda: no infactible).

    Retorna
    -------
    inicio_servicio : dict {nodo: minuto_inicio_servicio}
    atraso_total    : suma de minutos de atraso en todos los clientes
    exceso_jornada  : minutos que la jornada supera T_max_min (δk)
    retorno_min     : minuto de retorno al depósito
    """
    if not ruta:
        return {}, 0.0, 0.0, params.a_deposito

    t = params.a_deposito   # Salida del depósito (09:00 = 540 min)
    prev = 0
    inicio_servicio: dict[int, float] = {}
    atraso_total = 0.0

    for nodo in ruta:
        t += tiempo[prev, nodo]
        a_i, b_i = ventanas.get(nodo, (params.a_deposito, params.b_deposito))

        # Esperar si llegamos antes de la apertura de ventana
        if t < a_i:
            t = a_i

        inicio_servicio[nodo] = t

        # Atraso = max(0, llegada - cierre_ventana)  → ventana blanda
        atraso_total += max(0.0, t - b_i)

        t += params.t_servicio_min  # Tiempo de servicio en el cliente
        prev = nodo

    # Retorno al depósito
    t += tiempo[prev, 0]
    retorno = t

    # Exceso de jornada respecto a T_max_min (normativa)
    jornada = retorno - params.a_deposito
    exceso_jornada = max(0.0, jornada - params.T_max_min)

    return inicio_servicio, atraso_total, exceso_jornada, retorno


def _fo_ruta(
    ruta: list[int],
    dist: dict,
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
) -> float:
    """
    Función objetivo de una sola ruta, SIN costo fijo de vehículo.
    El costo fijo se contabiliza a nivel de solución completa.

    FO_ruta = c_km·km + α·atraso_total + β·exceso_jornada
    """
    if not ruta:
        return 0.0
    km = _km_ruta(ruta, dist)
    _, atraso, exceso, _ = _simular_ruta(ruta, tiempo, ventanas, params)
    return (
        params.c_km * km
        + params.alpha_clp_min * atraso
        + params.beta_clp_min * exceso
    )


def _fo_solucion(
    solucion: list[list[int]],
    dist: dict,
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
) -> float:
    """
    Función objetivo completa de la solución.
    FO = c_fijo·|vehículos activos| + Σ FO_ruta

    Idéntica a la FO del modelo m4_3_soft.
    """
    rutas_activas = [r for r in solucion if r]
    fo = params.c_fijo_vehiculo * len(rutas_activas)
    for r in rutas_activas:
        fo += _fo_ruta(r, dist, tiempo, ventanas, params)
    return fo


def _secuencia_con_deposito(ruta: list[int]) -> list[int]:
    """[c1, c2, ..., cn] → [0, c1, c2, ..., cn, 0]"""
    return [0] + ruta + [0]


# =============================================================================
# HEURÍSTICO CONSTRUCTIVO — Nearest Neighbor
# =============================================================================

def _construir_solucion_nn(
    clientes: list[int],
    demanda: dict,
    dist: dict,
    Q: float,
) -> list[list[int]]:
    """
    Construye solución inicial con Nearest Neighbor.
    Desde el depósito, agrega el cliente más cercano que quepa en el vehículo.
    Abre nueva ruta cuando no cabe ningún cliente más.
    """
    no_vis = set(clientes)
    rutas = []

    while no_vis:
        ruta: list[int] = []
        carga = 0.0
        actual = 0  # depósito

        while True:
            mejor = None
            mejor_d = float("inf")
            for c in no_vis:
                if carga + demanda.get(c, 0.0) <= Q + 1e-9:
                    d = dist[actual, c]
                    if d < mejor_d:
                        mejor_d = d
                        mejor = c
            if mejor is None:
                break
            ruta.append(mejor)
            carga += demanda.get(mejor, 0.0)
            no_vis.remove(mejor)
            actual = mejor

        if ruta:
            rutas.append(ruta)

    return rutas


# =============================================================================
# OPERADORES DE BÚSQUEDA LOCAL (evalúan FO completa con ventanas de tiempo)
# =============================================================================

# ---------------------------------------------------------------------------
# N1: 2-opt intra-ruta
# ---------------------------------------------------------------------------

def _bl_n1(
    solucion: list[list[int]],
    dist: dict,
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
) -> list[list[int]]:
    """
    2-opt intra-ruta: evalúa la FO completa de la ruta (con ventanas de tiempo).
    Para cada par (i,j), considera invertir el segmento ruta[i:j+1].
    Acepta primera mejora y reinicia. Repite hasta óptimo local en cada ruta.
    """
    sol = [r[:] for r in solucion]

    for ri in range(len(sol)):
        ruta = sol[ri]
        n = len(ruta)
        if n < 2:
            continue

        mejorado = True
        while mejorado:
            mejorado = False
            fo_act = _fo_ruta(ruta, dist, tiempo, ventanas, params)

            for i in range(n - 1):
                for j in range(i + 1, n):
                    candidato = ruta[:i] + ruta[i:j + 1][::-1] + ruta[j + 1:]
                    fo_cand = _fo_ruta(candidato, dist, tiempo, ventanas, params)

                    if fo_cand < fo_act - 1e-4:
                        ruta = candidato
                        fo_act = fo_cand
                        mejorado = True
                        break

                if mejorado:
                    break

        sol[ri] = ruta

    return sol


# ---------------------------------------------------------------------------
# N2: Or-opt — relocación de 1 nodo (intra e inter-ruta)
# ---------------------------------------------------------------------------

def _bl_n2(
    solucion: list[list[int]],
    dist: dict,
    tiempo: dict,
    demanda: dict,
    ventanas: dict,
    Q: float,
    params: ParametrosSoft,
) -> list[list[int]]:
    """
    Or-opt: intenta reubicar cada nodo en la posición que más reduzca la FO.
    Considera posiciones en la misma ruta (intra) y en otras rutas (inter).
    Si la ruta origen queda vacía, se ahorra el costo fijo del vehículo.
    Acepta primera mejora y reinicia.
    """
    sol = [r[:] for r in solucion]
    mejorado = True

    while mejorado:
        mejorado = False
        nr = len(sol)

        for ri in range(nr):
            for pi in range(len(sol[ri])):
                nodo = sol[ri][pi]
                ri_sin = sol[ri][:pi] + sol[ri][pi + 1:]  # ruta ri sin el nodo

                # Ahorro en costo fijo si ri queda vacía (un vehículo menos)
                delta_fijo = -params.c_fijo_vehiculo if not ri_sin else 0.0

                fo_ri_act = _fo_ruta(sol[ri], dist, tiempo, ventanas, params)

                mejor_delta = 1e-4      # mejora mínima aceptable
                mejor_ins = None        # (rj, posición_inserción)

                for rj in range(nr):
                    if rj == ri:
                        # --- Intra-ruta: mover nodo a otra posición en la misma ruta ---
                        fo_act = fo_ri_act  # FO antes (con nodo en posición pi)
                        for ins in range(len(ri_sin) + 1):
                            nueva_ruta = ri_sin[:ins] + [nodo] + ri_sin[ins:]
                            fo_nueva = _fo_ruta(nueva_ruta, dist, tiempo, ventanas, params)
                            delta = fo_nueva - fo_act
                            if delta < -mejor_delta:
                                mejor_delta = -delta
                                mejor_ins = (rj, ins)
                    else:
                        # --- Inter-ruta: mover nodo a otra ruta ---
                        if _carga_ruta(sol[rj], demanda) + demanda.get(nodo, 0.0) > Q + 1e-9:
                            continue  # violación de capacidad

                        # FO de ri sin el nodo (puede ser 0 si queda vacía)
                        fo_ri_nueva = _fo_ruta(ri_sin, dist, tiempo, ventanas, params)
                        fo_rj_act   = _fo_ruta(sol[rj], dist, tiempo, ventanas, params)

                        for ins in range(len(sol[rj]) + 1):
                            nueva_rj = sol[rj][:ins] + [nodo] + sol[rj][ins:]
                            fo_rj_nueva = _fo_ruta(nueva_rj, dist, tiempo, ventanas, params)

                            delta = (
                                (fo_ri_nueva - fo_ri_act)
                                + (fo_rj_nueva - fo_rj_act)
                                + delta_fijo
                            )
                            if delta < -mejor_delta:
                                mejor_delta = -delta
                                mejor_ins = (rj, ins)

                if mejor_ins is not None:
                    rj, ins = mejor_ins
                    sol[ri] = ri_sin

                    if rj == ri:
                        sol[ri].insert(ins, nodo)
                    else:
                        sol[rj] = sol[rj][:ins] + [nodo] + sol[rj][ins:]

                    sol = [r for r in sol if r]     # eliminar rutas vacías
                    mejorado = True
                    break   # reiniciar desde el primer nodo

            if mejorado:
                break

    return sol


# ---------------------------------------------------------------------------
# N3: Intercambio de nodos entre rutas distintas
# ---------------------------------------------------------------------------

def _bl_n3(
    solucion: list[list[int]],
    dist: dict,
    tiempo: dict,
    demanda: dict,
    ventanas: dict,
    Q: float,
    params: ParametrosSoft,
) -> list[list[int]]:
    """
    Intercambia un nodo de la ruta ri con uno de la ruta rj (ri ≠ rj).
    Verifica factibilidad de capacidad y evalúa FO completa.
    Acepta primera mejora y reinicia.
    """
    sol = [r[:] for r in solucion]
    mejorado = True

    while mejorado:
        mejorado = False
        nr = len(sol)

        for ri in range(nr):
            for pi in range(len(sol[ri])):
                ni = sol[ri][pi]

                for rj in range(ri + 1, nr):
                    for pj in range(len(sol[rj])):
                        nj = sol[rj][pj]

                        # Verificar capacidad después del intercambio
                        carga_ri_nueva = (
                            _carga_ruta(sol[ri], demanda)
                            - demanda.get(ni, 0.0)
                            + demanda.get(nj, 0.0)
                        )
                        carga_rj_nueva = (
                            _carga_ruta(sol[rj], demanda)
                            - demanda.get(nj, 0.0)
                            + demanda.get(ni, 0.0)
                        )
                        if carga_ri_nueva > Q + 1e-9 or carga_rj_nueva > Q + 1e-9:
                            continue

                        # Evaluar FO de rutas afectadas
                        fo_ri_act = _fo_ruta(sol[ri], dist, tiempo, ventanas, params)
                        fo_rj_act = _fo_ruta(sol[rj], dist, tiempo, ventanas, params)

                        nueva_ri = sol[ri][:pi] + [nj] + sol[ri][pi + 1:]
                        nueva_rj = sol[rj][:pj] + [ni] + sol[rj][pj + 1:]

                        fo_ri_nueva = _fo_ruta(nueva_ri, dist, tiempo, ventanas, params)
                        fo_rj_nueva = _fo_ruta(nueva_rj, dist, tiempo, ventanas, params)

                        if fo_ri_nueva + fo_rj_nueva < fo_ri_act + fo_rj_act - 1e-4:
                            sol[ri] = nueva_ri
                            sol[rj] = nueva_rj
                            mejorado = True
                            break

                    if mejorado:
                        break
                if mejorado:
                    break
            if mejorado:
                break

    return sol


# =============================================================================
# BÚSQUEDA LOCAL VND (Variable Neighborhood Descent)
# =============================================================================

def _vnd(
    solucion: list[list[int]],
    dist: dict,
    tiempo: dict,
    demanda: dict,
    ventanas: dict,
    Q: float,
    params: ParametrosSoft,
) -> list[list[int]]:
    """
    VND: aplica N1→N2→N3 en secuencia hasta alcanzar un óptimo local.
    Cada vez que una vecindad mejora la FO, reinicia desde N1.

    Usado como fase de búsqueda local dentro del ciclo VNS.
    """
    sol = solucion
    k = 1

    while k <= 3:
        fo_antes = _fo_solucion(sol, dist, tiempo, ventanas, params)

        if k == 1:
            nueva = _bl_n1(sol, dist, tiempo, ventanas, params)
        elif k == 2:
            nueva = _bl_n2(sol, dist, tiempo, demanda, ventanas, Q, params)
        else:
            nueva = _bl_n3(sol, dist, tiempo, demanda, ventanas, Q, params)

        fo_despues = _fo_solucion(nueva, dist, tiempo, ventanas, params)

        if fo_despues < fo_antes - 1e-4:
            sol = nueva
            k = 1       # Reiniciar desde N1 al encontrar mejora
        else:
            k += 1

    return sol


# =============================================================================
# FASE DE AGITACIÓN (SHAKING)
# =============================================================================

def _agitar(
    solucion: list[list[int]],
    k: int,
    demanda: dict,
    Q: float,
    rng: random.Random,
) -> list[list[int]]:
    """
    Aplica k movimientos aleatorios para escapar del óptimo local actual.
    El número de perturbaciones aumenta con k (más agresivo).

    k=1 → 2 reversales 2-opt aleatorios en rutas distintas
    k=2 → relocaliza 2 nodos aleatorios
    k=3 → 1 intercambio inter-ruta + 1 relocalización (perturbación mixta)

    Retorna la solución perturbada (factible en capacidad).
    """
    sol = [r[:] for r in solucion]

    def _random_2opt(s: list[list[int]]) -> list[list[int]]:
        """Reversal 2-opt aleatorio en una ruta con ≥2 nodos."""
        cands = [i for i, r in enumerate(s) if len(r) >= 2]
        if not cands:
            return s
        ri = rng.choice(cands)
        n = len(s[ri])
        i = rng.randint(0, n - 2)
        j = rng.randint(i + 1, n - 1)
        s[ri][i:j + 1] = s[ri][i:j + 1][::-1]
        return s

    def _random_reloc(s: list[list[int]]) -> list[list[int]]:
        """Relocaliza un nodo aleatorio en una posición aleatoria factible."""
        nonempty = [i for i, r in enumerate(s) if r]
        if not nonempty:
            return s
        ri = rng.choice(nonempty)
        pi = rng.randint(0, len(s[ri]) - 1)
        nodo = s[ri][pi]
        s[ri] = s[ri][:pi] + s[ri][pi + 1:]

        destinos = list(range(len(s)))
        rng.shuffle(destinos)
        insertado = False
        for rj in destinos:
            if _carga_ruta(s[rj], demanda) + demanda.get(nodo, 0.0) <= Q + 1e-9:
                ins = rng.randint(0, len(s[rj]))
                s[rj] = s[rj][:ins] + [nodo] + s[rj][ins:]
                insertado = True
                break

        if not insertado:    # reponer si ninguna ruta tiene capacidad
            s[ri] = s[ri][:pi] + [nodo] + s[ri][pi:]

        return [r for r in s if r]

    def _random_swap(s: list[list[int]]) -> list[list[int]]:
        """Intercambio inter-ruta aleatorio (respeta capacidad)."""
        nonempty = [i for i, r in enumerate(s) if r]
        if len(nonempty) < 2:
            return s
        ri, rj = rng.sample(nonempty, 2)
        pi = rng.randint(0, len(s[ri]) - 1)
        pj = rng.randint(0, len(s[rj]) - 1)
        ni, nj = s[ri][pi], s[rj][pj]

        ci = _carga_ruta(s[ri], demanda) - demanda.get(ni, 0.0) + demanda.get(nj, 0.0)
        cj = _carga_ruta(s[rj], demanda) - demanda.get(nj, 0.0) + demanda.get(ni, 0.0)
        if ci <= Q + 1e-9 and cj <= Q + 1e-9:
            s[ri][pi] = nj
            s[rj][pj] = ni
        return s

    if k == 1:
        sol = _random_2opt(sol)
        sol = _random_2opt(sol)         # dos perturbaciones para escapar de óptimo N1
    elif k == 2:
        sol = _random_reloc(sol)
        sol = _random_reloc(sol)        # dos relocalizaciones
    elif k == 3:
        sol = _random_swap(sol)         # perturbación mixta
        sol = _random_reloc(sol)

    return sol


# =============================================================================
# CONSTRUCCIÓN DE RESULTADO (formato ResultadoSoft de m4_3_soft)
# =============================================================================

def _construir_resultado(
    solucion: list[list[int]],
    demanda: dict,
    orden_por_nodo: dict,
    dist: dict,
    tiempo: dict,
    ventanas: dict,
    params: ParametrosSoft,
    t_resolucion: float,
    fecha_operacion: str,
) -> ResultadoSoft:
    """
    Convierte la solución interna del VNS al formato ResultadoSoft,
    idéntico al que produce m4_3_soft para permitir comparación directa.
    """
    rutas_obj: list[RutaSoft] = []
    km_tot           = 0.0
    costo_km_tot     = 0.0
    costo_penal_tot  = 0.0
    costo_exceso_tot = 0.0
    cargas_pct: list[float] = []
    clientes_con_atraso = 0

    for idx, ruta in enumerate([r for r in solucion if r], start=1):
        sec = _secuencia_con_deposito(ruta)
        km      = _km_ruta(ruta, dist)
        carga   = _carga_ruta(ruta, demanda)

        inicio_srv, atraso_total, exceso, retorno = _simular_ruta(ruta, tiempo, ventanas, params)

        t_viaje = sum(tiempo[sec[i], sec[i + 1]] for i in range(len(sec) - 1))
        t_total = t_viaje + params.t_servicio_min * len(ruta)

        costo_km     = params.c_km * km
        costo_penal  = params.alpha_clp_min * atraso_total
        costo_exceso = params.beta_clp_min * exceso

        km_tot          += km
        costo_km_tot    += costo_km
        costo_penal_tot += costo_penal
        costo_exceso_tot+= costo_exceso
        cargas_pct.append(carga / params.Q * 100)

        # Atrasos por nodo individual
        atraso_dict: dict[int, float] = {}
        for nodo in ruta:
            _, b_i = ventanas.get(nodo, (params.a_deposito, params.b_deposito))
            at = max(0.0, inicio_srv.get(nodo, 0.0) - b_i)
            if at > 0.01:
                atraso_dict[nodo] = round(at, 1)
                clientes_con_atraso += 1

        if exceso > 0.01:
            logger.warning(
                f"Vehiculo {idx}: exceso de jornada {exceso:.0f} min ({exceso / 60:.1f}h)"
            )

        ordenes = [orden_por_nodo[n] for n in ruta if n in orden_por_nodo]

        rutas_obj.append(RutaSoft(
            vehiculo_id          = idx,
            secuencia_nodos      = sec,
            secuencia_ordenes    = ordenes,
            km_ruta              = round(km, 3),
            carga_kg             = round(carga, 3),
            tiempo_ruta_min      = round(t_total, 1),
            costo_km_ruta        = round(costo_km, 0),
            inicio_servicio      = {n: round(v, 1) for n, v in inicio_srv.items()},
            atraso_min           = atraso_dict,
            retorno_deposito_min = round(retorno, 1),
            exceso_jornada_min   = round(exceso, 1),
        ))

    n_veh        = len(rutas_obj)
    costo_fijo   = params.c_fijo_vehiculo * n_veh
    costo_total  = costo_km_tot + costo_fijo + costo_penal_tot + costo_exceso_tot
    carga_prom   = round(sum(cargas_pct) / len(cargas_pct), 1) if cargas_pct else 0.0

    return ResultadoSoft(
        estado                   = "Feasible",
        rutas                    = rutas_obj,
        costo_total_clp          = round(costo_total, 0),
        costo_km_clp             = round(costo_km_tot, 0),
        costo_fijo_clp           = round(costo_fijo, 0),
        costo_penalizacion_clp   = round(costo_penal_tot, 0),
        costo_exceso_jornada_clp = round(costo_exceso_tot, 0),
        km_totales               = round(km_tot, 3),
        vehiculos_usados         = n_veh,
        clientes_atendidos       = sum(len(r) for r in solucion if r),
        clientes_con_atraso      = clientes_con_atraso,
        carga_promedio_pct       = carga_prom,
        tiempo_resolucion_seg    = round(t_resolucion, 1),
        parametros               = params,
        fecha_operacion          = fecha_operacion,
    )


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def resolver_vns(
    df_ordenes: pd.DataFrame,
    dist: dict,
    tiempo: dict,
    params: ParametrosSoft | None = None,
    ventanas_tiempo: dict | None = None,
    fecha_operacion: str = "",
    tiempo_max_seg: float = 600.0,
    max_iter_sin_mejora: int | None = 40,
    umbral_mejora_pct: float = 0.01,
    kmax: int = 3,
    semilla: int | None = None,
) -> ResultadoSoft:
    """
    Resuelve el CVRPTW con ventanas blandas usando VNS + VND.

    Interfaz compatible con resolver_cvrptw_soft() de m4_3_soft:
    mismos parámetros de entrada, misma estructura de salida (ResultadoSoft).

    Criterio de parada
    ------------------
    Principal  : estancamiento — max_iter_sin_mejora iteraciones completas
                 (un ciclo k=1→kmax) sin mejorar la mejor FO global en al
                 menos umbral_mejora_pct %. Cuando se detecta mejora, el
                 contador se reinicia a 0.
    Safety stop: tiempo_max_seg — evita ejecuciones infinitas en instancias
                 grandes. Si max_iter_sin_mejora=None, actúa como criterio único.

    Parámetros
    ----------
    df_ordenes           : DataFrame de M3 — necesita 'nodo_id' y 'peso_kg'
    dist                 : dict {(i,j): km} de M2
    tiempo               : dict {(i,j): min} de M2
    params               : ParametrosSoft. Si es None, usa valores del capstone.
    ventanas_tiempo      : dict {nodo_id: (a_i, b_i)} en minutos desde medianoche.
    fecha_operacion      : 'YYYY-MM-DD' para registrar en el resultado
    tiempo_max_seg       : safety stop en segundos (default 600)
    max_iter_sin_mejora  : iteraciones sin mejora antes de detener (default 40).
                           None → usar solo criterio de tiempo.
    umbral_mejora_pct    : mejora mínima sobre la mejor FO para resetear el
                           contador (default 0.01 = 0.01%). Mejoras menores
                           no resetean el contador de estancamiento.
    kmax                 : número de vecindades (default 3)
    semilla              : semilla aleatoria para reproducibilidad

    Retorna
    -------
    ResultadoSoft — misma estructura que m4_3_soft para comparación directa
    """
    if params is None:
        params = ParametrosSoft()

    t0 = _time.time()
    rng = random.Random(semilla)

    # -------------------------------------------------------------------------
    # 1. Preparar datos
    # -------------------------------------------------------------------------
    df = df_ordenes[df_ordenes["nodo_id"].notna()].copy()
    df["nodo_id"] = df["nodo_id"].astype(int)

    if df.empty:
        logger.error("No hay ordenes con nodo_id. Revisa M2.")
        return ResultadoSoft(estado="Error", parametros=params, fecha_operacion=fecha_operacion)

    clientes = sorted(df["nodo_id"].tolist())
    demanda: dict[int, float] = {}
    orden_por_nodo: dict[int, str] = {}

    for _, row in df.iterrows():
        nid = int(row["nodo_id"])
        demanda[nid]        = float(row["peso_kg"])
        orden_por_nodo[nid] = str(row["numero_orden"])

    Q = params.Q

    # Advertir órdenes que superan la capacidad
    sobrecargadas = [c for c in clientes if demanda[c] > Q]
    if sobrecargadas:
        logger.warning(
            f"{len(sobrecargadas)} ordenes superan capacidad ({Q} kg): "
            f"{[orden_por_nodo[c] for c in sobrecargadas]}"
        )

    # -------------------------------------------------------------------------
    # 2. Ventanas de tiempo
    # -------------------------------------------------------------------------
    ventanas: dict[int, tuple[float, float]] = {
        n: (params.a_deposito, params.b_deposito) for n in clientes
    }
    ventanas[0] = (params.a_deposito, params.b_deposito)

    if ventanas_tiempo:
        for nid, (a, b) in ventanas_tiempo.items():
            if nid in ventanas:
                ventanas[nid] = (float(a), float(b))

    demanda_total = sum(demanda[c] for c in clientes)
    criterio_str = (
        f"estancamiento={max_iter_sin_mejora}iter/{umbral_mejora_pct}% | safety={tiempo_max_seg}s"
        if max_iter_sin_mejora is not None
        else f"tiempo={tiempo_max_seg}s"
    )
    logger.info(
        f"Instancia VNS-Soft: {len(clientes)} clientes | "
        f"Demanda: {demanda_total:.1f} kg | "
        f"kmax={kmax} | Criterio: {criterio_str} | "
        f"Ventana: {_min_a_hora(params.a_deposito)}-{_min_a_hora(params.b_deposito)}"
    )

    # -------------------------------------------------------------------------
    # 3. Solución inicial: Nearest Neighbor + VND
    # -------------------------------------------------------------------------
    logger.info("Construyendo solucion inicial (Nearest Neighbor + VND)...")
    sol_actual = _construir_solucion_nn(clientes, demanda, dist, Q)
    sol_actual = _vnd(sol_actual, dist, tiempo, demanda, ventanas, Q, params)
    fo_actual  = _fo_solucion(sol_actual, dist, tiempo, ventanas, params)

    logger.info(
        f"Solucion inicial: {len(sol_actual)} rutas | "
        f"FO = ${fo_actual:,.0f} CLP"
    )

    mejor_sol = [r[:] for r in sol_actual]
    mejor_fo  = fo_actual

    # -------------------------------------------------------------------------
    # 4. Ciclo VNS principal
    # -------------------------------------------------------------------------
    iteracion        = 0
    mejoras          = 0
    iter_sin_mejora  = 0
    stats_mejoras    = {1: 0, 2: 0, 3: 0}
    motivo_parada    = "Safety stop (tiempo limite)"
    umbral_abs       = mejor_fo * umbral_mejora_pct / 100.0  # se actualiza al mejorar
    log_conv: list   = []  # registro de convergencia por iteración VNS

    while _time.time() - t0 < tiempo_max_seg:

        # Criterio principal: estancamiento
        if max_iter_sin_mejora is not None and iter_sin_mejora >= max_iter_sin_mejora:
            motivo_parada = f"Estancamiento ({iter_sin_mejora} iter sin mejora)"
            break

        k = 1
        mejoro_esta_iter = False

        while k <= kmax:
            if _time.time() - t0 >= tiempo_max_seg:
                break

            # Fase 1: Agitación en vecindad Nk
            sol_agitada = _agitar(sol_actual, k, demanda, Q, rng)

            # Fase 2: Búsqueda local VND desde la solución agitada
            sol_bl = _vnd(sol_agitada, dist, tiempo, demanda, ventanas, Q, params)
            fo_bl  = _fo_solucion(sol_bl, dist, tiempo, ventanas, params)

            # Fase 3: Criterio de aceptación y cambio de vecindad
            k_usado          = k      # guardar vecindad antes de actualizar k
            es_mejora_global = False  # flag para el log

            if fo_bl < fo_actual - 1e-4:
                sol_actual = sol_bl
                fo_actual  = fo_bl
                stats_mejoras[k] += 1

                # Comprobar si la mejora sobre el MEJOR global supera el umbral
                mejora_global = mejor_fo - fo_actual
                if mejora_global > umbral_abs:
                    mejor_sol        = [r[:] for r in sol_actual]
                    mejor_fo         = fo_actual
                    umbral_abs       = mejor_fo * umbral_mejora_pct / 100.0
                    mejoras         += 1
                    mejoro_esta_iter = True
                    es_mejora_global = True
                    logger.info(
                        f"  iter={iteracion} k={k} | sin_mejora={iter_sin_mejora} → "
                        f"Nuevo mejor: ${mejor_fo:,.0f} (mejora {mejora_global:+.2f})"
                    )

                k = 1   # Volver a N1 al encontrar mejora local
            else:
                k += 1

            # Registrar este ciclo en el log de convergencia
            log_conv.append({
                "iteracion":            iteracion,
                "mejor_costo":          round(mejor_fo, 0),
                "costo_actual":         round(fo_bl, 0),
                "neighborhood":         f"N{k_usado}",
                "mejora":               es_mejora_global,
                "tiempo_acumulado_seg": round(_time.time() - t0, 2),
            })

        # Actualizar contador de estancamiento al final de la iteración completa
        if mejoro_esta_iter:
            iter_sin_mejora = 0
        else:
            iter_sin_mejora += 1

        iteracion += 1

    else:
        # El while terminó por tiempo (no por break de estancamiento)
        motivo_parada = f"Safety stop (tiempo limite {tiempo_max_seg:.0f}s)"

    t_total = _time.time() - t0
    logger.info(
        f"VNS completado | Motivo: {motivo_parada} | "
        f"{iteracion} iteraciones | {mejoras} mejoras globales | "
        f"Tiempo: {t_total:.1f}s | stats(N1/N2/N3): "
        f"{stats_mejoras[1]}/{stats_mejoras[2]}/{stats_mejoras[3]}"
    )

    # -------------------------------------------------------------------------
    # 5. Construir resultado en formato ResultadoSoft
    # -------------------------------------------------------------------------
    resultado = _construir_resultado(
        solucion        = mejor_sol,
        demanda         = demanda,
        orden_por_nodo  = orden_por_nodo,
        dist            = dist,
        tiempo          = tiempo,
        ventanas        = ventanas,
        params          = params,
        t_resolucion    = t_total,
        fecha_operacion = fecha_operacion,
    )

    resultado.log_convergencia = log_conv  # adjuntar historial al resultado
    _imprimir_resultado(resultado, iteracion, mejoras, stats_mejoras, motivo_parada)
    return resultado


# =============================================================================
# UTILIDADES DE IMPRESIÓN Y COMPARACIÓN
# =============================================================================

def _imprimir_resultado(
    resultado: ResultadoSoft,
    iteraciones: int,
    mejoras: int,
    stats: dict,
    motivo_parada: str = "",
) -> None:
    """Log del resultado en el mismo formato que m4_3_soft._imprimir_resultado."""
    sep = "=" * 60
    logger.info(sep)
    logger.info(f"RESULTADO VNS-Soft — {resultado.fecha_operacion}")
    logger.info(f"Estado                 : {resultado.estado}  (metaheuristica)")
    logger.info(f"Motivo de parada       : {motivo_parada}")
    logger.info(f"Costo total            : ${resultado.costo_total_clp:,.0f} CLP")
    logger.info(f"  Costo km             : ${resultado.costo_km_clp:,.0f}")
    logger.info(f"  Costo fijo flota     : ${resultado.costo_fijo_clp:,.0f}")
    logger.info(f"  Penalizacion atraso  : ${resultado.costo_penalizacion_clp:,.0f}")
    logger.info(f"  Penalizacion jornada : ${resultado.costo_exceso_jornada_clp:,.0f}")
    logger.info(f"Km totales             : {resultado.km_totales:.2f} km")
    logger.info(f"Vehiculos usados       : {resultado.vehiculos_usados}")
    logger.info(f"Clientes               : {resultado.clientes_atendidos}")
    logger.info(f"Clientes con atraso    : {resultado.clientes_con_atraso}")
    logger.info(f"Carga promedio         : {resultado.carga_promedio_pct:.1f}%")
    logger.info(f"Tiempo solver          : {resultado.tiempo_resolucion_seg:.1f}s")
    logger.info(f"Iteraciones VNS        : {iteraciones} | Mejoras: {mejoras} | "
                f"Stats(N1/N2/N3): {stats[1]}/{stats[2]}/{stats[3]}")
    logger.info(sep)

    for ruta in resultado.rutas:
        nstr = " -> ".join("DEP" if n == 0 else f"C{n}" for n in ruta.secuencia_nodos)
        logger.info(
            f"  V{ruta.vehiculo_id}: {nstr}  "
            f"[{ruta.km_ruta:.1f}km | {ruta.carga_kg:.0f}kg]"
        )
        for nid in ruta.secuencia_nodos:
            if nid == 0:
                continue
            hora   = _min_a_hora(ruta.inicio_servicio.get(nid, 0))
            atraso = ruta.atraso_min.get(nid, 0)
            sufijo = f"  ** ATRASO {atraso:.0f} min **" if atraso > 0 else ""
            logger.info(f"       C{nid}: {hora}{sufijo}")
        if ruta.exceso_jornada_min > 0:
            logger.info(
                f"       Retorno: {_min_a_hora(ruta.retorno_deposito_min)} "
                f"| Exceso jornada: {ruta.exceso_jornada_min:.0f} min"
            )


def comparar_vns_vs_soft(
    resultado_vns: ResultadoSoft,
    resultado_soft: ResultadoSoft,
) -> float:
    """
    Imprime tabla comparativa VNS vs modelo exacto soft.
    Retorna el gap porcentual en costo total.

    Gap = (costo_VNS - costo_Exacto) / costo_Exacto × 100
    Positivo → VNS es más caro que el exacto.
    Negativo → VNS es más barato (posible cuando el exacto no es óptimo global).
    """
    exacto_es_optimo = resultado_soft.estado == "Optimal"
    referencia = "optimo global" if exacto_es_optimo else "mejor factible CBC"

    sep = "=" * 67
    print(f"\n{sep}")
    print(f"  COMPARACION: VNS vs CVRPTW-Soft Exacto (PuLP/CBC)")
    print(f"  {'Metrica':<32} {'VNS':>12} {'Exacto':>12} {'Gap%':>8}")
    print(f"  {'-'*67}")

    def _fila(label: str, vns_v: float, ex_v: float, fmt: str = ",.0f", suf: str = "") -> None:
        gap_str = ""
        if ex_v and abs(ex_v) > 1e-9:
            g = (vns_v - ex_v) / abs(ex_v) * 100
            gap_str = f"{g:+.1f}%"
        print(f"  {label:<32} {vns_v:{fmt}}{suf:>3} {ex_v:{fmt}}{suf:>3} {gap_str:>8}")

    _fila("Costo total CLP",
          resultado_vns.costo_total_clp, resultado_soft.costo_total_clp)
    _fila("  Costo km",
          resultado_vns.costo_km_clp, resultado_soft.costo_km_clp)
    _fila("  Costo fijo flota",
          resultado_vns.costo_fijo_clp, resultado_soft.costo_fijo_clp)
    _fila("  Penalizacion atraso",
          resultado_vns.costo_penalizacion_clp, resultado_soft.costo_penalizacion_clp)
    _fila("  Penalizacion jornada",
          resultado_vns.costo_exceso_jornada_clp, resultado_soft.costo_exceso_jornada_clp)
    _fila("Km totales",
          resultado_vns.km_totales, resultado_soft.km_totales, fmt=".2f", suf=" km")
    _fila("Vehiculos usados",
          resultado_vns.vehiculos_usados, resultado_soft.vehiculos_usados, fmt=".0f")
    _fila("Clientes con atraso",
          resultado_vns.clientes_con_atraso, resultado_soft.clientes_con_atraso, fmt=".0f")
    _fila("Tiempo solver",
          resultado_vns.tiempo_resolucion_seg, resultado_soft.tiempo_resolucion_seg,
          fmt=".1f", suf=" s")

    # Fila de estado y gap del solver exacto
    print(f"  {'-'*67}")
    estado_exacto_str = resultado_soft.estado
    if not exacto_es_optimo:
        estado_exacto_str += f"  (gap CBC: {resultado_soft.gap_optimalidad_pct:.1f}%)"
    print(f"  {'Estado solver exacto':<32} {'':>12} {estado_exacto_str:>20}")
    if not exacto_es_optimo and resultado_soft.lower_bound_clp > 0:
        print(
            f"  {'Lower bound CBC':<32} {'':>12} "
            f"${resultado_soft.lower_bound_clp:>19,.0f}"
        )

    gap = 0.0
    if resultado_soft.costo_total_clp > 1e-9:
        gap = (
            (resultado_vns.costo_total_clp - resultado_soft.costo_total_clp)
            / resultado_soft.costo_total_clp * 100
        )

    print(f"  {'-'*67}")
    print(f"  Gap VNS vs {referencia:<22}: {gap:+.2f}%")
    if gap < 0 and not exacto_es_optimo:
        print(
            "  * Gap negativo: VNS encontro solucion mas barata que CBC.\n"
            "    Esto es posible porque CBC no termino — no supera al optimo global."
        )
    elif gap >= 0 and exacto_es_optimo:
        print("  (positivo = VNS peor que optimo global)")
    print(f"{sep}\n")

    return gap


# =============================================================================
# EJECUCIÓN DIRECTA — demo comparativo VNS vs Exacto Soft
# =============================================================================

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from modulos.m4_3_soft import resolver_cvrptw_soft

    print("\n" + "=" * 65)
    print("  MODULO 4.4 — VNS para CVRPTW con ventanas blandas")
    print("  Demo comparativo: VNS vs Exacto Soft (misma instancia)")
    print("=" * 65 + "\n")

    # -------------------------------------------------------------------------
    # Instancia de prueba: 12 clientes, ventanas individuales variadas
    # Se diseña para que el NN genere rutas subóptimas y el VNS mejore.
    # -------------------------------------------------------------------------
    coords = {
        0:  (0.0, 0.0),     # Depósito
        1:  (2.0, 3.0),  2:  (5.0, 1.0),  3:  (7.0, 4.0),
        4:  (3.0, 7.0),  5:  (6.0, 6.0),  6:  (1.0, 5.0),
        7:  (8.0, 2.0),  8:  (4.0, 4.0),  9:  (9.0, 7.0),
        10: (2.0, 9.0),  11: (5.5, 8.5),  12: (7.5, 5.0),
    }

    def _dist_e(a, b):
        return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

    nodos = list(coords.keys())
    dist_t  = {(i, j): _dist_e(coords[i], coords[j]) for i in nodos for j in nodos if i != j}
    tiempo_t = {(i, j): v * 2.4 for (i, j), v in dist_t.items()}   # min ≈ km × 2.4

    # Demandas (kg)
    demandas_t = {
        1: 200, 2: 150, 3: 300, 4: 180,
        5: 250, 6: 120, 7: 200, 8: 175,
        9: 320, 10: 140, 11: 210, 12: 180,
    }

    # Ventanas de tiempo variadas (minutos desde medianoche)
    # Algunos clientes tienen ventana estrecha para generar penalizaciones
    ventanas_t = {
        0:  (540, 1140),    # Depósito 09:00–19:00
        1:  (540, 660),     # 09:00–11:00 (ventana estrecha)
        2:  (540, 1140),    3:  (720, 1020),   # 12:00–17:00
        4:  (540, 780),     # 09:00–13:00
        5:  (600, 1140),    6:  (540, 720),    # 09:00–12:00
        7:  (660, 1140),    8:  (540, 900),
        9:  (780, 1140),    # 13:00–19:00
        10: (540, 780),     11: (600, 1020),
        12: (540, 1140),
    }

    # DataFrame de órdenes
    df_t = pd.DataFrame([
        {"numero_orden": f"ORD-{i:03d}", "nodo_id": i, "peso_kg": demandas_t[i]}
        for i in range(1, 13)
    ])

    params_t = ParametrosSoft(
        Q=750,
        c_km=220,
        c_fijo_vehiculo=65_000,
        alpha_clp_min=5_000 / 60,
        beta_clp_min=5_000 / 60,
        T_max_min=600,
        tiempo_limite_seg=60,
    )

    # -------------------------------------------------------------------------
    # Resolver con VNS
    # -------------------------------------------------------------------------
    print("[1/2] Resolviendo con VNS (15 segundos)...")
    res_vns = resolver_vns(
        df_ordenes      = df_t,
        dist            = dist_t,
        tiempo          = tiempo_t,
        params          = params_t,
        ventanas_tiempo = ventanas_t,
        fecha_operacion = "2026-12-18",
        tiempo_max_seg  = 15,
        semilla         = 42,
    )

    # -------------------------------------------------------------------------
    # Resolver con modelo exacto soft (para calcular gap)
    # -------------------------------------------------------------------------
    print("\n[2/2] Resolviendo con modelo exacto Soft (PuLP/CBC, 60s)...")
    res_soft = resolver_cvrptw_soft(
        df_ordenes      = df_t,
        dist            = dist_t,
        tiempo          = tiempo_t,
        params          = params_t,
        ventanas_tiempo = ventanas_t,
        fecha_operacion = "2026-12-18",
    )

    # -------------------------------------------------------------------------
    # Comparación
    # -------------------------------------------------------------------------
    gap = comparar_vns_vs_soft(res_vns, res_soft)

    print(f"Gap final VNS vs Exacto: {gap:+.2f}%\n")
