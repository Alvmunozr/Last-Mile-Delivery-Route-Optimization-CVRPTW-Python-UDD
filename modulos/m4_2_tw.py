# =============================================================================
# MÓDULO 4.2 — CVRPTW con ventanas de tiempo duras (PuLP / CBC)
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Extiende el CVRP base (m4_1_exacto) incorporando restricciones temporales.
#
# Formulación — sección 5.2 del capstone:
#   Mantiene restricciones R1–R8 del CVRP base.
#   Agrega variables w[i,k] (instante de inicio de servicio) y R9–R12.
#
# Ventanas de tiempo:
#   Por defecto todos los clientes heredan la ventana de operación del depósito
#   [a₀, b₀] = [09:00, 19:00].  Se pueden pasar ventanas individuales via
#   el argumento `ventanas_tiempo`.
#
# Unidades de tiempo: minutos desde la medianoche.
#   09:00 = 540 min   |   19:00 = 1140 min
#
# Interfaz:
#   Entrada : df_ordenes (M3), dist, tiempo (M2), ventanas opcionales
#   Salida  : ResultadoCVRPTW — rutas + horarios de servicio por nodo
# =============================================================================

import logging
import time as _time
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import pulp

# Reutilizar estructuras base del módulo 4.1
from modulos.m4_1_exacto import (
    ParametrosCVRP,
    RutaVehiculo,
    _reconstruir_ruta,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M4.2-TW] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# PARÁMETROS EXTENDIDOS
# =============================================================================

@dataclass
class ParametrosCVRPTW(ParametrosCVRP):
    """
    Extiende ParametrosCVRP con los parámetros temporales del CVRPTW.
    """
    # Ventana de operación del depósito (minutos desde medianoche)
    a_deposito: float = 540.0    # 09:00
    b_deposito: float = 1140.0   # 19:00

    # Big-M para restricción R9 (debe ser ≥ max(b_i) + max(t_ij) + max(s_i))
    # 1440 min = 24 h — valor conservador y seguro
    M_tiempo: float = 1440.0


# =============================================================================
# RESULTADO EXTENDIDO
# =============================================================================

@dataclass
class RutaTW(RutaVehiculo):
    """Extiende RutaVehiculo con los horarios de inicio de servicio."""
    # dict {nodo_id: minutos_desde_medianoche}
    inicio_servicio: dict = field(default_factory=dict)

    def hora_str(self, nodo_id: int) -> str:
        """Convierte el instante de inicio a string 'HH:MM'."""
        mins = self.inicio_servicio.get(nodo_id)
        if mins is None:
            return "--:--"
        h = int(mins) // 60
        m = int(mins) % 60
        return f"{h:02d}:{m:02d}"


@dataclass
class ResultadoCVRPTW:
    estado: str
    rutas: list[RutaTW]           = field(default_factory=list)

    # KPIs
    costo_total_clp: float        = 0.0
    km_totales: float             = 0.0
    vehiculos_usados: int         = 0
    clientes_atendidos: int       = 0
    carga_promedio_pct: float     = 0.0
    tiempo_resolucion_seg: float  = 0.0

    parametros: ParametrosCVRPTW  = None
    fecha_operacion: str          = ""


# =============================================================================
# CONSTRUCCIÓN DEL MODELO CVRPTW
# =============================================================================

def _construir_modelo_tw(
    N: list[int],
    C: list[int],
    K: list[int],
    d: dict,
    t: dict,
    demanda: dict,
    ventanas: dict,        # {nodo_id: (a_i, b_i)} en minutos desde medianoche
    params: ParametrosCVRPTW,
) -> tuple[pulp.LpProblem, dict, dict, dict]:
    """
    Construye el modelo PuLP para CVRPTW.
    Restricciones R1–R8 (CVRP base) + R9–R12 (ventanas de tiempo).

    Retorna (prob, x, u, w)
    """
    prob = pulp.LpProblem("CVRPTW", pulp.LpMinimize)
    M = params.M_tiempo

    # -------------------------------------------------------------------------
    # Variables de decisión
    # -------------------------------------------------------------------------
    # x[i,j,k] ∈ {0,1}  — R8
    x = pulp.LpVariable.dicts(
        "x",
        [(i, j, k) for i in N for j in N for k in K if i != j],
        cat="Binary",
    )

    # u[i,k] ≥ 0  — carga acumulada MTZ  — R8
    u = pulp.LpVariable.dicts(
        "u",
        [(i, k) for i in C for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # w[i,k] ≥ 0  — instante de inicio de servicio en nodo i por vehículo k — R12
    w = pulp.LpVariable.dicts(
        "w",
        [(i, k) for i in N for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # -------------------------------------------------------------------------
    # Función objetivo: Min Z = Σk Σ(i,j) dij · xijk  (igual al CVRP base)
    # -------------------------------------------------------------------------
    prob += (
        pulp.lpSum(
            d[i, j] * x[i, j, k]
            for i in N for j in N for k in K if i != j
        )
    ), "FO_Distancia_Total"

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
    # R3 — Capacidad
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(demanda[i] * x[i, j, k] for i in C for j in N if i != j)
            <= params.Q,
            f"R3_v{k}",
        )

    # -------------------------------------------------------------------------
    # R4 — Salida del depósito (obligatoria)
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[0, j, k] for j in C) == 1,
            f"R4_v{k}",
        )

    # -------------------------------------------------------------------------
    # R5 — Retorno al depósito (obligatorio)
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[i, 0, k] for i in C) == 1,
            f"R5_v{k}",
        )

    # -------------------------------------------------------------------------
    # R6 — MTZ subtour elimination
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
    # R9 — Consistencia temporal (Big-M)
    # wjk ≥ wik + si + tij − M·(1 − xijk)   ∀i∈N, j∈N₀, i≠j, k∈K
    # -------------------------------------------------------------------------
    for i in N:
        for j in C:            # j ∈ N₀ (clientes)
            if i != j:
                s_i = params.t_servicio_min if i != 0 else 0.0
                for k in K:
                    prob += (
                        w[j, k] >= w[i, k] + s_i + t[i, j]
                        - M * (1 - x[i, j, k]),
                        f"R9_{i}_{j}_v{k}",
                    )

    # -------------------------------------------------------------------------
    # R10 — No iniciar antes de la apertura de la ventana
    # wik ≥ ai   ∀i∈N, k∈K
    # -------------------------------------------------------------------------
    for i in N:
        a_i = ventanas[i][0]
        for k in K:
            prob += (w[i, k] >= a_i, f"R10_{i}_v{k}")

    # -------------------------------------------------------------------------
    # R11 — No iniciar después del cierre de la ventana
    # wik ≤ bi   ∀i∈N, k∈K
    # -------------------------------------------------------------------------
    for i in N:
        b_i = ventanas[i][1]
        for k in K:
            prob += (w[i, k] <= b_i, f"R11_{i}_v{k}")

    return prob, x, u, w


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def resolver_cvrptw(
    df_ordenes: pd.DataFrame,
    dist: dict,
    tiempo: dict,
    params: ParametrosCVRPTW | None = None,
    ventanas_tiempo: dict | None = None,
    fecha_operacion: str = "",
) -> ResultadoCVRPTW:
    """
    Resuelve el CVRPTW con PuLP/CBC.

    Parámetros
    ----------
    df_ordenes      : DataFrame de M3 — debe tener 'nodo_id' y 'peso_kg'
    dist            : dict {(i,j): km} de M2
    tiempo          : dict {(i,j): min} de M2
    params          : ParametrosCVRPTW. Si es None usa valores del capstone.
    ventanas_tiempo : dict {nodo_id: (a_i, b_i)} en minutos desde medianoche.
                      Si es None, todos los clientes heredan la ventana del depósito.
    fecha_operacion : 'YYYY-MM-DD' para el registro del resultado.

    Retorna
    -------
    ResultadoCVRPTW con rutas y horarios de servicio.
    """
    if params is None:
        params = ParametrosCVRPTW()

    t0 = _time.time()

    # -------------------------------------------------------------------------
    # 1. Preparar conjuntos y datos
    # -------------------------------------------------------------------------
    df = df_ordenes[df_ordenes["nodo_id"].notna()].copy()
    df["nodo_id"] = df["nodo_id"].astype(int)

    if df.empty:
        logger.error("No hay ordenes con nodo_id. Revisa M2.")
        return ResultadoCVRPTW(estado="Error", parametros=params)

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

    # K adaptativo — igual que en CVRP base
    k_minimo = math.ceil(demanda_total / params.Q)
    k_maximo = min(params.M_veh, len(C))
    K_size   = max(k_minimo, 1)

    if K_size > k_maximo:
        logger.error(
            f"Demanda total ({demanda_total:.1f} kg) requiere {K_size} vehiculos "
            f"pero solo hay {k_maximo} disponibles. Infactible."
        )
        return ResultadoCVRPTW(estado="Infeasible", parametros=params, fecha_operacion=fecha_operacion)

    K = list(range(1, K_size + 1))

    # -------------------------------------------------------------------------
    # 2. Construir ventanas de tiempo
    # -------------------------------------------------------------------------
    # Ventana del depósito
    ventanas = {0: (params.a_deposito, params.b_deposito)}

    # Ventanas por defecto para clientes = ventana del depósito
    for nid in C:
        ventanas[nid] = (params.a_deposito, params.b_deposito)

    # Sobreescribir con ventanas individuales si se proveen
    if ventanas_tiempo:
        for nid, (a, b) in ventanas_tiempo.items():
            if nid in ventanas:
                ventanas[nid] = (float(a), float(b))

    logger.info(
        f"Instancia CVRPTW: {len(C)} clientes | "
        f"Demanda: {demanda_total:.1f} kg | "
        f"K = {K_size} | "
        f"Ventana deposito: {_min_a_hora(params.a_deposito)}–{_min_a_hora(params.b_deposito)}"
    )

    # -------------------------------------------------------------------------
    # 3. Construir y resolver modelo
    # -------------------------------------------------------------------------
    logger.info("Construyendo modelo CVRPTW...")
    prob, x, u, w = _construir_modelo_tw(N, C, K, dist, tiempo, demanda, ventanas, params)

    logger.info(
        f"Modelo: {len(prob.variables())} variables, "
        f"{len(prob.constraints)} restricciones"
    )
    logger.info(f"Resolviendo con CBC (limite {params.tiempo_limite_seg}s)...")

    solver = pulp.PULP_CBC_CMD(msg=1, timeLimit=params.tiempo_limite_seg)
    prob.solve(solver)

    estado_pulp  = pulp.LpStatus[prob.status]
    t_resolucion = _time.time() - t0
    logger.info(f"Estado: {estado_pulp} | Tiempo: {t_resolucion:.1f}s")

    if prob.status not in (1, -1):
        return ResultadoCVRPTW(
            estado=estado_pulp,
            tiempo_resolucion_seg=t_resolucion,
            parametros=params,
            fecha_operacion=fecha_operacion,
        )

    if prob.status == -1:
        return ResultadoCVRPTW(
            estado="Infeasible",
            tiempo_resolucion_seg=t_resolucion,
            parametros=params,
            fecha_operacion=fecha_operacion,
        )

    # -------------------------------------------------------------------------
    # 4. Extraer solución con horarios
    # -------------------------------------------------------------------------
    rutas          = []
    km_totales     = 0.0
    costo_km_total = 0.0
    cargas_pct     = []

    for k in K:
        secuencia = _reconstruir_ruta(0, N, k, x)
        clientes_ruta = [nid for nid in secuencia if nid != 0]

        if not clientes_ruta:
            # Vehículo sin clientes (no debería ocurrir con R4=1, pero por seguridad)
            logger.warning(f"Vehiculo {k} no tiene clientes asignados.")
            continue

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

        # Horarios de inicio de servicio por nodo
        inicio_servicio = {}
        for nid in clientes_ruta:
            val = pulp.value(w[nid, k])
            if val is not None:
                inicio_servicio[nid] = round(val, 1)

        # Verificar advertencias de jornada
        t_total_h = t_total_min / 60
        if t_total_h > params.horas_jornada_ext:
            logger.warning(
                f"Vehiculo {k}: ruta de {t_total_h:.1f}h supera jornada extendida."
            )
        elif t_total_h > params.horas_jornada:
            logger.info(
                f"Vehiculo {k}: ruta de {t_total_h:.1f}h requiere extension."
            )

        rutas.append(RutaTW(
            vehiculo_id       = k,
            secuencia_nodos   = secuencia,
            secuencia_ordenes = ordenes_ruta,
            km_ruta           = round(km_ruta, 3),
            carga_kg          = round(carga_ruta, 3),
            tiempo_ruta_min   = round(t_total_min, 1),
            costo_km_ruta     = round(costo_km_ruta, 0),
            inicio_servicio   = inicio_servicio,
        ))

    resultado = ResultadoCVRPTW(
        estado               = "Optimal" if prob.status == 1 else "Feasible",
        rutas                = rutas,
        costo_total_clp      = round(costo_km_total, 0),
        km_totales           = round(km_totales, 3),
        vehiculos_usados     = len(K),
        clientes_atendidos   = len(C),
        carga_promedio_pct   = round(sum(cargas_pct) / len(cargas_pct), 1) if cargas_pct else 0.0,
        tiempo_resolucion_seg= round(t_resolucion, 1),
        parametros           = params,
        fecha_operacion      = fecha_operacion,
    )

    _imprimir_resultado(resultado)
    return resultado


# =============================================================================
# UTILIDADES
# =============================================================================

def _min_a_hora(minutos: float) -> str:
    """Convierte minutos desde medianoche a string 'HH:MM'."""
    h = int(minutos) // 60
    m = int(minutos) % 60
    return f"{h:02d}:{m:02d}"


def _imprimir_resultado(resultado: ResultadoCVRPTW) -> None:
    sep = "=" * 60
    logger.info(sep)
    logger.info(f"RESULTADO CVRPTW — {resultado.fecha_operacion}")
    logger.info(f"Estado           : {resultado.estado}")
    logger.info(f"Km totales       : {resultado.km_totales:.2f} km  (FO)")
    logger.info(f"Costo total CLP  : ${resultado.costo_total_clp:,.0f}  (c_km x km)")
    logger.info(f"Vehiculos        : {resultado.vehiculos_usados}")
    logger.info(f"Clientes         : {resultado.clientes_atendidos}")
    logger.info(f"Carga promedio   : {resultado.carga_promedio_pct:.1f}%")
    logger.info(f"Tiempo solver    : {resultado.tiempo_resolucion_seg:.1f}s")
    logger.info(sep)
    for ruta in resultado.rutas:
        nodos_str = " -> ".join(
            "DEP" if n == 0 else f"C{n}" for n in ruta.secuencia_nodos
        )
        horas_str = " | ".join(
            f"C{nid}={ruta.hora_str(nid)}"
            for nid in ruta.secuencia_nodos if nid != 0
        )
        logger.info(
            f"  V{ruta.vehiculo_id}: {nodos_str}  "
            f"[{ruta.km_ruta:.1f}km | {ruta.carga_kg:.0f}kg]"
        )
        logger.info(f"           Inicio servicio: {horas_str}")


def resultado_a_dataframe(resultado: ResultadoCVRPTW, df_ordenes: pd.DataFrame) -> pd.DataFrame:
    """DataFrame plano para M5 — una fila por cliente con horario de servicio."""
    filas = []
    for ruta in resultado.rutas:
        clientes_en_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        for pos, nodo_id in enumerate(clientes_en_ruta, start=1):
            fila_orden = df_ordenes[df_ordenes["nodo_id"] == nodo_id]
            if fila_orden.empty:
                continue
            row = fila_orden.iloc[0]
            inicio = ruta.inicio_servicio.get(nodo_id)
            filas.append({
                "fecha_operacion":    resultado.fecha_operacion,
                "vehiculo_id":        ruta.vehiculo_id,
                "posicion_ruta":      pos,
                "numero_orden":       row["numero_orden"],
                "nodo_id":            nodo_id,
                "nombre_cliente":     row.get("nombre_cliente", ""),
                "direccion":          row.get("direccion", ""),
                "peso_kg":            row.get("peso_kg", 0),
                "nivel_prioridad":    row.get("nivel_prioridad", 0),
                "inicio_servicio_min": inicio,
                "inicio_servicio_hora": _min_a_hora(inicio) if inicio else "--:--",
                "km_ruta":            ruta.km_ruta,
                "carga_ruta_kg":      ruta.carga_kg,
                "tiempo_ruta_min":    ruta.tiempo_ruta_min,
            })
    return pd.DataFrame(filas)


# =============================================================================
# EJECUCIÓN DIRECTA (demo)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from modulos.m1_ingesta import cargar_ordenes_del_dia
    from modulos.m2_geo import geocodificar_ordenes, _construir_matrices_haversine, DEPOSITO_DEFAULT
    from modulos.m3_prioridad import procesar_prioridades

    fecha = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    sep = "=" * 60

    print(f"\n{sep}")
    print(f"  MODULO 4.2 — CVRPTW (PuLP/CBC)")
    print(f"  Fecha: {fecha}")
    print(f"{sep}\n")

    # Pipeline M1 → M2 → M3
    print("Cargando datos (M1)...")
    df_ordenes = cargar_ordenes_del_dia(fecha)
    if df_ordenes.empty:
        print(f"Sin ordenes para {fecha}.")
        sys.exit(0)

    print(f"Geocodificando {len(df_ordenes)} ordenes (M2)...")
    df_geo = geocodificar_ordenes(df_ordenes)
    df_geo = df_geo[df_geo["lat"].notna()].reset_index(drop=True)
    df_geo["nodo_id"] = range(1, len(df_geo) + 1)

    nodos = [DEPOSITO_DEFAULT] + list(zip(df_geo["lat"], df_geo["lon"]))
    dist, tiempo = _construir_matrices_haversine(nodos)

    print("Asignando prioridades (M3)...")
    df_prio, _ = procesar_prioridades(df_geo, fecha_operacion=fecha)

    # Parámetros
    params = ParametrosCVRPTW()
    print(f"\nParametros del modelo:")
    print(f"  Capacidad vehiculo : {params.Q} kg")
    print(f"  Costo por km       : ${params.c_km} CLP  (reporte)")
    print(f"  Ventana deposito   : {_min_a_hora(params.a_deposito)} - {_min_a_hora(params.b_deposito)}")
    print(f"  Tiempo servicio    : {params.t_servicio_min} min/cliente")
    print(f"  Big-M              : {params.M_tiempo} min")
    print(f"  Limite solver      : {params.tiempo_limite_seg}s\n")

    resultado = resolver_cvrptw(df_prio, dist, tiempo, params, fecha_operacion=fecha)

    if resultado.estado in ("Optimal", "Feasible"):
        print(f"\n{sep}")
        print(f"  RESUMEN DE RUTAS CON HORARIOS")
        print(f"{sep}")
        for ruta in resultado.rutas:
            print(f"\n  Vehiculo {ruta.vehiculo_id}:")
            print(f"    Ruta   : {' -> '.join('DEP' if n==0 else f'C{n}' for n in ruta.secuencia_nodos)}")
            print(f"    Km     : {ruta.km_ruta:.2f} km")
            print(f"    Carga  : {ruta.carga_kg:.1f} kg / {params.Q} kg ({ruta.carga_kg/params.Q*100:.1f}%)")
            print(f"    Tiempo : {ruta.tiempo_ruta_min:.0f} min ({ruta.tiempo_ruta_min/60:.1f}h)")
            print(f"    Horarios de servicio:")
            for nid in ruta.secuencia_nodos:
                if nid == 0:
                    continue
                orden = ruta.secuencia_ordenes[ruta.secuencia_nodos.index(nid) - 1] \
                    if nid in ruta.secuencia_nodos else "?"
                print(f"      C{nid:2d}: {ruta.hora_str(nid)}  ({orden})")

        print(f"\n{sep}")
        print(f"  KPIs GLOBALES")
        print(f"  Km totales     : {resultado.km_totales:.2f} km  (FO minimizada)")
        print(f"  Costo CLP      : ${resultado.costo_total_clp:,.0f}  (c_km x km)")
        print(f"  Vehiculos      : {resultado.vehiculos_usados}")
        print(f"  Clientes       : {resultado.clientes_atendidos}")
        print(f"  Carga promedio : {resultado.carga_promedio_pct:.1f}%")
        print(f"  Tiempo solver  : {resultado.tiempo_resolucion_seg:.1f}s")
        print(f"{sep}\n")
    else:
        print(f"\nSolucion no encontrada. Estado: {resultado.estado}\n")
