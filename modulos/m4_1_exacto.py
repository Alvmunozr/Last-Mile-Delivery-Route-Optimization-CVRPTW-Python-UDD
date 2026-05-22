# =============================================================================
# MÓDULO 4.1 — Optimización exacta CVRP base (PuLP / CBC)
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Formulación matemática:
#   VRP Capacitado base — minimiza distancia total recorrida
#   cij = dij  (costo de arco = distancia en km)
#   Sin variable y[k]: todos los K vehículos deben salir y retornar
#   Restricciones R1–R8 según especificación del capstone (sección 5.1)
#
# Parámetros de referencia (supuestos del capstone):
#   Vehículo   : Suzuki APV — 750 kg, 3.7 m³
#   Capacidad  : 750 kg  (sensibilidad ±20%)
#   c_km       : $220 CLP/km (combustible + desgaste) — solo para reporte CLP
#   Velocidad  : 25 km/h base (sensibilidad 20–35 km/h)
#   t_servicio : 15 min/cliente
#   Jornada    : 09:00–19:00 (10 h), extensión máx 2 h con incentivo
#   K vehículos: determinado adaptativamente — ceil(demanda_total / Q)
#
# Interfaz:
#   Entrada : df_ordenes (M3), dist {(i,j):km}, tiempo {(i,j):min}
#   Salida  : ResultadoCVRP con rutas, costos y KPIs para M5
# =============================================================================

import logging
import time as _time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pulp

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M4.1-Exacto] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# PARÁMETROS DEL MODELO
# =============================================================================

@dataclass
class ParametrosCVRP:
    """
    Parámetros del modelo CVRP.
    Valores base según supuestos del capstone (sensibilidad configurable).
    """
    # --- Vehículo ---
    Q: float   = 750    # Capacidad máxima (kg) — Suzuki APV
    M_veh: int = 10     # Flota máxima disponible (K se determina adaptativamente)

    # --- Costos (para reporte en CLP — no entran en la FO del modelo base) ---
    c_km: float          = 220      # CLP/km (combustible + desgaste)

    # --- Tiempo y operación ---
    velocidad_kmh: float  = 25.0    # km/h promedio urbano Santiago
    t_servicio_min: float = 15.0    # min por entrega (descarga + firma)
    hora_inicio: float    = 9.0     # 09:00 — inicio jornada
    hora_fin: float       = 19.0    # 19:00 — cierre ventana
    hora_fin_ext: float   = 21.0    # 21:00 — máximo con extensión incentivada

    # --- Solver ---
    tiempo_limite_seg: int = 300    # segundos máximos para CBC

    @property
    def horas_jornada(self) -> float:
        return self.hora_fin - self.hora_inicio

    @property
    def horas_jornada_ext(self) -> float:
        return self.hora_fin_ext - self.hora_inicio


# =============================================================================
# RESULTADO DEL MODELO
# =============================================================================

@dataclass
class RutaVehiculo:
    vehiculo_id: int
    secuencia_nodos: list[int]           # [0, i, j, ..., 0]
    secuencia_ordenes: list[str]         # [numero_orden de cada cliente]
    km_ruta: float
    carga_kg: float
    tiempo_ruta_min: float               # viaje + servicio
    costo_km_ruta: float

@dataclass
class ResultadoCVRP:
    estado: str                          # 'Optimal' | 'Feasible' | 'Infeasible' | 'Error'
    rutas: list[RutaVehiculo] = field(default_factory=list)

    # KPIs globales
    costo_total_clp: float    = 0.0   # c_km * km_totales (reporte)
    penalizacion_clp: float   = 0.0
    km_totales: float         = 0.0
    vehiculos_usados: int     = 0     # igual a K (todos obligatorios)
    clientes_atendidos: int   = 0
    carga_promedio_pct: float = 0.0      # % capacidad promedio por vehículo

    tiempo_resolucion_seg: float = 0.0
    parametros: ParametrosCVRP   = None
    fecha_operacion: str         = ""


# =============================================================================
# MODELO PULP — CONSTRUCCIÓN Y RESOLUCIÓN
# =============================================================================

def _construir_modelo(
    N: list[int],
    C: list[int],
    K: list[int],
    d: dict,
    demanda: dict,
    params: ParametrosCVRP,
) -> tuple[pulp.LpProblem, dict, dict]:
    """
    Construye el modelo PuLP para CVRP base con restricciones R1–R8.
    Sin variable y[k]: todos los K vehículos son obligatorios (R4=1, R5=1).
    Función objetivo: Min Z = Σk Σ(i,j) dij * xijk  (minimiza km totales).

    Retorna (prob, x, u)
    """
    prob = pulp.LpProblem("CVRP_Base", pulp.LpMinimize)

    # -------------------------------------------------------------------------
    # Variables de decisión
    # -------------------------------------------------------------------------
    # x[i,j,k] = 1 si vehículo k recorre arco (i,j)  — R8
    x = pulp.LpVariable.dicts(
        "x",
        [(i, j, k) for i in N for j in N for k in K if i != j],
        cat="Binary",
    )

    # u[i,k] = carga acumulada del vehículo k al llegar al nodo i (MTZ) — R8
    u = pulp.LpVariable.dicts(
        "u",
        [(i, k) for i in C for k in K],
        lowBound=0,
        cat="Continuous",
    )

    # -------------------------------------------------------------------------
    # Función objetivo: Min Z = Σk Σ(i,j)∈A  dij · xijk
    # cij = dij  →  minimiza distancia total recorrida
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
            f"R1_visita_unica_{i}",
        )

    # -------------------------------------------------------------------------
    # R2 — Conservación de flujo
    # -------------------------------------------------------------------------
    for h in C:
        for k in K:
            prob += (
                pulp.lpSum(x[i, h, k] for i in N if i != h)
                == pulp.lpSum(x[h, j, k] for j in N if j != h),
                f"R2_flujo_{h}_v{k}",
            )

    # -------------------------------------------------------------------------
    # R3 — Capacidad del vehículo
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(
                demanda[i] * x[i, j, k]
                for i in C for j in N if i != j
            ) <= params.Q,
            f"R3_capacidad_v{k}",
        )

    # -------------------------------------------------------------------------
    # R4 — Salida del depósito (obligatoria para todos los vehículos)
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[0, j, k] for j in C) == 1,
            f"R4_salida_v{k}",
        )

    # -------------------------------------------------------------------------
    # R5 — Retorno al depósito (obligatorio para todos los vehículos)
    # -------------------------------------------------------------------------
    for k in K:
        prob += (
            pulp.lpSum(x[i, 0, k] for i in C) == 1,
            f"R5_retorno_v{k}",
        )

    # -------------------------------------------------------------------------
    # R6 — Eliminación de subtours (MTZ)
    # -------------------------------------------------------------------------
    for i in C:
        for j in C:
            if i != j:
                for k in K:
                    prob += (
                        u[i, k] - u[j, k] + params.Q * x[i, j, k]
                        <= params.Q - demanda[j],
                        f"R6_MTZ_{i}_{j}_v{k}",
                    )

    # -------------------------------------------------------------------------
    # R7 — Cotas de carga acumulada
    # -------------------------------------------------------------------------
    for i in C:
        for k in K:
            prob += (u[i, k] >= demanda[i], f"R7_lb_{i}_v{k}")
            prob += (u[i, k] <= params.Q,   f"R7_ub_{i}_v{k}")

    return prob, x, u


def _reconstruir_ruta(
    nodo_inicio: int,
    N: list[int],
    k: int,
    x: dict,
) -> list[int]:
    """
    Reconstruye la secuencia de nodos de una ruta a partir de x[i,j,k].
    Retorna lista [0, i1, i2, ..., 0].
    """
    ruta = [0]
    actual = 0
    visitados = set()

    while True:
        siguiente = None
        for j in N:
            if j != actual and (actual, j, k) in x:
                if pulp.value(x[actual, j, k]) is not None and pulp.value(x[actual, j, k]) > 0.5:
                    if j not in visitados:
                        siguiente = j
                        break
        if siguiente is None or siguiente == 0:
            ruta.append(0)
            break
        visitados.add(siguiente)
        ruta.append(siguiente)
        actual = siguiente

    return ruta


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def resolver_cvrp_exacto(
    df_ordenes: pd.DataFrame,
    dist: dict,
    tiempo: dict,
    params: ParametrosCVRP | None = None,
    fecha_operacion: str = "",
) -> ResultadoCVRP:
    """
    Resuelve el CVRP exacto con PuLP/CBC para las órdenes del día.

    Parámetros
    ----------
    df_ordenes      : DataFrame de M3 — debe tener 'nodo_id' y 'peso_kg'
    dist            : dict {(i,j): km} de M2
    tiempo          : dict {(i,j): min} de M2
    params          : ParametrosCVRP. Si es None, usa valores base del capstone.
    fecha_operacion : string 'YYYY-MM-DD' para registrar en el resultado

    Retorna
    -------
    ResultadoCVRP con rutas, costos y KPIs
    """
    if params is None:
        params = ParametrosCVRP()

    t0 = _time.time()

    # -------------------------------------------------------------------------
    # 1. Construir conjuntos y parámetros desde el DataFrame
    # -------------------------------------------------------------------------
    # Filtrar órdenes con nodo_id válido
    df = df_ordenes[df_ordenes["nodo_id"].notna()].copy()
    df["nodo_id"] = df["nodo_id"].astype(int)

    if df.empty:
        logger.error("No hay ordenes con nodo_id asignado. Revisa M2.")
        return ResultadoCVRP(estado="Error", parametros=params)

    # Verificar que ninguna orden individual supere la capacidad del vehículo
    sobrecargadas = df[df["peso_kg"] > params.Q]
    if not sobrecargadas.empty:
        logger.warning(
            f"{len(sobrecargadas)} ordenes superan la capacidad del vehiculo ({params.Q} kg): "
            f"{list(sobrecargadas['numero_orden'])}"
        )

    # Conjuntos
    clientes_nodos = sorted(df["nodo_id"].tolist())   # [1, 2, ..., n]
    N = [0] + clientes_nodos                           # todos los nodos
    C = clientes_nodos                                 # solo clientes

    # Demanda por nodo
    demanda = {0: 0.0}
    orden_por_nodo = {}
    for _, row in df.iterrows():
        nid = int(row["nodo_id"])
        demanda[nid]        = float(row["peso_kg"])
        orden_por_nodo[nid] = str(row["numero_orden"])

    demanda_total = sum(demanda[i] for i in C)

    # K = número de vehículos a usar
    # Todos los K vehículos son obligatorios (R4=1, R5=1), por lo que:
    #   - K >= ceil(demanda_total / Q)  para que sea factible en capacidad
    #   - K <= len(C)                   para que cada vehículo pueda visitar al menos 1 cliente
    import math
    k_minimo  = math.ceil(demanda_total / params.Q)
    k_maximo  = min(params.M_veh, len(C))
    K_size    = max(k_minimo, 1)

    if K_size > k_maximo:
        logger.error(
            f"Demanda total ({demanda_total:.1f} kg) requiere {K_size} vehiculos "
            f"pero solo hay {k_maximo} disponibles. Infactible."
        )
        return ResultadoCVRP(estado="Infeasible", parametros=params, fecha_operacion=fecha_operacion)

    K = list(range(1, K_size + 1))

    logger.info(
        f"Instancia: {len(C)} clientes | "
        f"Demanda total: {demanda_total:.1f} kg | "
        f"Vehiculos K = {K_size} (min requerido: {k_minimo}, max disponible: {k_maximo})"
    )

    # -------------------------------------------------------------------------
    # 2. Construir y resolver modelo
    # -------------------------------------------------------------------------
    logger.info("Construyendo modelo PuLP...")
    prob, x, u = _construir_modelo(N, C, K, dist, demanda, params)

    logger.info(
        f"Modelo: {len(prob.variables())} variables, "
        f"{len(prob.constraints)} restricciones"
    )
    logger.info(f"Resolviendo con CBC (limite {params.tiempo_limite_seg}s)...")

    solver = pulp.PULP_CBC_CMD(msg=1, timeLimit=params.tiempo_limite_seg)
    prob.solve(solver)

    estado_pulp = pulp.LpStatus[prob.status]
    t_resolucion = _time.time() - t0

    logger.info(f"Estado solver: {estado_pulp} | Tiempo: {t_resolucion:.1f}s")

    if prob.status not in (1, -1):  # 1=Optimal, -1=Infeasible
        return ResultadoCVRP(
            estado=estado_pulp,
            tiempo_resolucion_seg=t_resolucion,
            parametros=params,
            fecha_operacion=fecha_operacion,
        )

    if prob.status == -1:
        return ResultadoCVRP(
            estado="Infeasible",
            tiempo_resolucion_seg=t_resolucion,
            parametros=params,
            fecha_operacion=fecha_operacion,
        )

    # -------------------------------------------------------------------------
    # 3. Extraer solución
    # -------------------------------------------------------------------------
    rutas          = []
    km_totales     = 0.0
    costo_km_total = 0.0
    cargas_pct     = []

    # Todos los K vehículos son obligatorios — se itera sobre todos
    for k in K:
        secuencia = _reconstruir_ruta(0, N, k, x)
        ordenes_ruta = [
            orden_por_nodo[nid]
            for nid in secuencia
            if nid != 0 and nid in orden_por_nodo
        ]

        km_ruta     = sum(dist[secuencia[i], secuencia[i + 1]] for i in range(len(secuencia) - 1))
        carga_ruta  = sum(demanda.get(nid, 0) for nid in secuencia if nid != 0)
        t_viaje_min = sum(tiempo[secuencia[i], secuencia[i + 1]] for i in range(len(secuencia) - 1))
        t_servicio  = params.t_servicio_min * (len(secuencia) - 2)  # clientes = nodos - 2 depósitos
        t_total_min = t_viaje_min + t_servicio

        costo_km_ruta   = params.c_km * km_ruta
        km_totales      += km_ruta
        costo_km_total  += costo_km_ruta
        cargas_pct.append(carga_ruta / params.Q * 100)

        # Advertir si la ruta supera la jornada
        t_total_h = t_total_min / 60
        if t_total_h > params.horas_jornada_ext:
            logger.warning(
                f"Vehiculo {k}: ruta de {t_total_h:.1f}h supera jornada extendida "
                f"({params.horas_jornada_ext}h)."
            )
        elif t_total_h > params.horas_jornada:
            logger.info(
                f"Vehiculo {k}: ruta de {t_total_h:.1f}h requiere extension de jornada."
            )

        rutas.append(RutaVehiculo(
            vehiculo_id        = k,
            secuencia_nodos    = secuencia,
            secuencia_ordenes  = ordenes_ruta,
            km_ruta            = round(km_ruta, 3),
            carga_kg           = round(carga_ruta, 3),
            tiempo_ruta_min    = round(t_total_min, 1),
            costo_km_ruta      = round(costo_km_ruta, 0),
        ))

    resultado = ResultadoCVRP(
        estado               = "Optimal" if prob.status == 1 else "Feasible",
        rutas                = rutas,
        costo_total_clp      = round(costo_km_total, 0),   # c_km * km_totales
        penalizacion_clp     = 0.0,
        km_totales           = round(km_totales, 3),
        vehiculos_usados     = len(K),                      # todos K obligatorios
        clientes_atendidos   = len(C),
        carga_promedio_pct   = round(sum(cargas_pct) / len(cargas_pct), 1) if cargas_pct else 0.0,
        tiempo_resolucion_seg= round(t_resolucion, 1),
        parametros           = params,
        fecha_operacion      = fecha_operacion,
    )

    _imprimir_resultado(resultado, orden_por_nodo)
    return resultado


# =============================================================================
# UTILIDADES DE IMPRESIÓN
# =============================================================================

def _imprimir_resultado(resultado: ResultadoCVRP, orden_por_nodo: dict) -> None:
    sep = "=" * 60
    logger.info(sep)
    logger.info(f"RESULTADO CVRP EXACTO — {resultado.fecha_operacion}")
    logger.info(f"Estado           : {resultado.estado}")
    logger.info(f"Costo total CLP  : ${resultado.costo_total_clp:,.0f} CLP  (c_km x km)")
    logger.info(f"Km totales       : {resultado.km_totales:.2f} km  (FO del modelo)")
    logger.info(f"Km totales       : {resultado.km_totales:.2f} km")
    logger.info(f"Vehiculos usados : {resultado.vehiculos_usados}")
    logger.info(f"Clientes         : {resultado.clientes_atendidos}")
    logger.info(f"Carga promedio   : {resultado.carga_promedio_pct:.1f}% de capacidad")
    logger.info(f"Tiempo solver    : {resultado.tiempo_resolucion_seg:.1f}s")
    logger.info(sep)

    for ruta in resultado.rutas:
        nodos_str = " -> ".join(
            "DEP" if n == 0 else f"C{n}" for n in ruta.secuencia_nodos
        )
        logger.info(
            f"  V{ruta.vehiculo_id}: {nodos_str} | "
            f"{ruta.km_ruta:.1f}km | "
            f"{ruta.carga_kg:.0f}kg | "
            f"{ruta.tiempo_ruta_min:.0f}min"
        )


def resultado_a_dataframe(resultado: ResultadoCVRP, df_ordenes: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte el resultado en un DataFrame plano para M5.
    Una fila por cliente, con su vehículo asignado y posición en ruta.
    """
    filas = []
    for ruta in resultado.rutas:
        clientes_en_ruta = [n for n in ruta.secuencia_nodos if n != 0]
        for pos, nodo_id in enumerate(clientes_en_ruta, start=1):
            fila_orden = df_ordenes[df_ordenes["nodo_id"] == nodo_id]
            if fila_orden.empty:
                continue
            row = fila_orden.iloc[0]
            filas.append({
                "fecha_operacion":   resultado.fecha_operacion,
                "vehiculo_id":       ruta.vehiculo_id,
                "posicion_ruta":     pos,
                "numero_orden":      row["numero_orden"],
                "nodo_id":           nodo_id,
                "nombre_cliente":    row.get("nombre_cliente", ""),
                "direccion":         row.get("direccion", ""),
                "peso_kg":           row.get("peso_kg", 0),
                "nivel_prioridad":   row.get("nivel_prioridad", 0),
                "km_ruta":           ruta.km_ruta,
                "carga_ruta_kg":     ruta.carga_kg,
                "tiempo_ruta_min":   ruta.tiempo_ruta_min,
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
    print(f"  MODULO 4.1 — CVRP Exacto (PuLP/CBC)")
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

    # Resolver
    params = ParametrosCVRP()
    print(f"\nParametros del modelo:")
    print(f"  Capacidad vehiculo : {params.Q} kg")
    print(f"  Costo por km       : ${params.c_km} CLP  (reporte)")
    print(f"  Max vehiculos      : {params.M_veh}")
    print(f"  Limite solver      : {params.tiempo_limite_seg}s\n")

    resultado = resolver_cvrp_exacto(df_prio, dist, tiempo, params, fecha_operacion=fecha)

    if resultado.estado in ("Optimal", "Feasible"):
        print(f"\n{sep}")
        print(f"  RESUMEN DE RUTAS")
        print(f"{sep}")
        for ruta in resultado.rutas:
            ordenes_str = ", ".join(ruta.secuencia_ordenes)
            print(f"\n  Vehiculo {ruta.vehiculo_id}:")
            print(f"    Ordenes  : {ordenes_str}")
            print(f"    Ruta     : {' -> '.join('DEP' if n==0 else f'C{n}' for n in ruta.secuencia_nodos)}")
            print(f"    Km       : {ruta.km_ruta:.2f} km")
            print(f"    Carga    : {ruta.carga_kg:.1f} kg / {params.Q} kg ({ruta.carga_kg/params.Q*100:.1f}%)")
            print(f"    Tiempo   : {ruta.tiempo_ruta_min:.0f} min ({ruta.tiempo_ruta_min/60:.1f}h)")

        print(f"\n{sep}")
        print(f"  KPIs GLOBALES")
        print(f"  Km totales       : {resultado.km_totales:.2f} km  (FO minimizada)")
        print(f"  Costo total CLP  : ${resultado.costo_total_clp:,.0f}  (c_km x km)")
        print(f"  Vehiculos usados : {resultado.vehiculos_usados}")
        print(f"  Clientes         : {resultado.clientes_atendidos}")
        print(f"  Carga promedio   : {resultado.carga_promedio_pct:.1f}%")
        print(f"  Tiempo solver    : {resultado.tiempo_resolucion_seg:.1f}s")
        print(f"{sep}\n")
    else:
        print(f"\nSolucion no encontrada. Estado: {resultado.estado}\n")
