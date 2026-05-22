# =============================================================================
# MÓDULO 3 — Lógica de prioridad
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Responsabilidad:
#   - Detectar órdenes retrasadas (fecha_despacho < fecha_operacion)
#   - Detectar órdenes con entrega fallida o incompleta (historial persistido)
#   - Incorporar órdenes pendientes del historial al pool del día
#   - Asignar nivel de prioridad (0–3) y penalización acumulada estimada
#   - Retornar DataFrame enriquecido listo para Módulo 4
#
# Niveles de prioridad
# --------------------
#   0 — Normal          : orden nueva sin retraso ni historial de fallo
#   1 — Incompleto      : tuvo intento previo fallido pero no está retrasada
#   2 — Retrasado       : fecha_despacho < fecha_operacion (sin intento registrado)
#   3 — Retrasado+Inc.  : retrasada Y con intento previo fallido (prioridad máxima)
#
# Interfaz
# --------
#   Entrada : DataFrame de m1_ingesta (cargar_ordenes_del_dia) + fecha_operacion
#   Salida  : DataFrame con columnas adicionales:
#               es_prioritario, nivel_prioridad, motivo_prioridad,
#               dias_retraso, intento_numero, penalizacion_acumulada_clp
# =============================================================================

import logging
import pandas as pd
from pathlib import Path
from datetime import date, datetime

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M3-Prioridad] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rutas por defecto
# ---------------------------------------------------------------------------
_BASE = Path(__file__).resolve().parent.parent / "datos_ultima_milla"
HISTORIAL_PATH = _BASE / "historial_entregas.csv"

# ---------------------------------------------------------------------------
# Parámetros del modelo (supuestos del capstone)
# ---------------------------------------------------------------------------
HORA_INICIO_OP            = 9.0        # 09:00 — inicio jornada
HORA_FIN_VENTANA          = 19.0       # 19:00 — cierre ventana de entrega
HORAS_JORNADA             = HORA_FIN_VENTANA - HORA_INICIO_OP   # 10 h/día
PENALIZACION_CLP_POR_HORA = 5_000      # $/hora de atraso (ventana blanda)

# Niveles de prioridad (constantes para legibilidad en M4)
PRIORIDAD_NORMAL        = 0
PRIORIDAD_INCOMPLETO    = 1
PRIORIDAD_RETRASADO     = 2
PRIORIDAD_RETRASADO_INC = 3

# Columnas que el historial debe contener
_COLS_HISTORIAL = [
    "numero_orden",
    "rut",
    "nombre_cliente",
    "direccion",
    "fecha_despacho_original",
    "peso_kg",
    "volumen_m3",
    "monto_pedido",
    "n_skus",
    "n_unidades",
    "excede_capacidad",
    "fecha_ultimo_intento",
    "intento_numero",
    "motivo_fallo",
    "estado",                  # 'pendiente' | 'entregado' | 'cancelado'
]


# =============================================================================
# GESTIÓN DEL HISTORIAL DE ENTREGAS
# =============================================================================

def _cargar_historial(ruta: Path = HISTORIAL_PATH) -> pd.DataFrame:
    """
    Carga el historial de entregas fallidas/incompletas desde CSV.
    Retorna DataFrame vacío (con esquema correcto) si el archivo no existe.
    """
    if not ruta.exists():
        logger.info("Historial no encontrado. Se usará historial vacío.")
        return pd.DataFrame(columns=_COLS_HISTORIAL)

    try:
        df = pd.read_csv(ruta, dtype={"numero_orden": str, "rut": str})
        df["fecha_despacho_original"] = pd.to_datetime(
            df["fecha_despacho_original"], errors="coerce"
        )
        df["fecha_ultimo_intento"] = pd.to_datetime(
            df["fecha_ultimo_intento"], errors="coerce"
        )
        df["intento_numero"] = pd.to_numeric(df["intento_numero"], errors="coerce").fillna(1).astype(int)
        logger.info(
            f"Historial cargado: {len(df)} registros "
            f"| pendientes: {(df['estado'] == 'pendiente').sum()}"
        )
        return df
    except Exception as e:
        logger.warning(f"No se pudo leer el historial ({e}). Se usará historial vacío.")
        return pd.DataFrame(columns=_COLS_HISTORIAL)


def _guardar_historial(df_hist: pd.DataFrame, ruta: Path = HISTORIAL_PATH) -> None:
    """Persiste el historial completo a CSV."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df_hist.to_csv(ruta, index=False, encoding="utf-8")
    logger.info(f"Historial guardado: {len(df_hist)} registros en {ruta.name}")


def registrar_entregas_fallidas(
    df_ordenes_fallidas: pd.DataFrame,
    fecha_intento: str | date,
    motivo: str = "entrega_fallida",
    historial_path: Path = HISTORIAL_PATH,
) -> None:
    """
    Registra órdenes que no pudieron entregarse en el historial.
    Debe llamarse al final del día, después de ejecutar las rutas.

    Parámetros
    ----------
    df_ordenes_fallidas : DataFrame con las órdenes no entregadas.
                          Debe tener las columnas base de m1_ingesta.
    fecha_intento       : fecha en que se intentó la entrega
    motivo              : razón del fallo ('ausente', 'direccion_erronea',
                          'excede_capacidad', 'tiempo_insuficiente', etc.)
    historial_path      : ruta del CSV de historial
    """
    if df_ordenes_fallidas.empty:
        logger.info("Sin órdenes fallidas para registrar.")
        return

    fecha_ts = pd.to_datetime(fecha_intento)
    hist = _cargar_historial(historial_path)

    nuevas_rows = []
    for _, row in df_ordenes_fallidas.iterrows():
        orden_id = str(row["numero_orden"])

        # Si ya existe en historial como pendiente, incrementar intento
        existente = hist[
            (hist["numero_orden"] == orden_id) & (hist["estado"] == "pendiente")
        ]
        if not existente.empty:
            idx = existente.index[0]
            hist.at[idx, "intento_numero"]   += 1
            hist.at[idx, "fecha_ultimo_intento"] = fecha_ts
            hist.at[idx, "motivo_fallo"]     = motivo
        else:
            nuevas_rows.append({
                "numero_orden":           orden_id,
                "rut":                    row.get("rut", ""),
                "nombre_cliente":         row.get("nombre_cliente", ""),
                "direccion":              row.get("direccion", ""),
                "fecha_despacho_original": row.get("fecha_despacho", fecha_ts),
                "peso_kg":               row.get("peso_kg", 0.0),
                "volumen_m3":            row.get("volumen_m3", 0.0),
                "monto_pedido":          row.get("monto_pedido", 0.0),
                "n_skus":                row.get("n_skus", 0),
                "n_unidades":            row.get("n_unidades", 0),
                "excede_capacidad":      row.get("excede_capacidad", False),
                "fecha_ultimo_intento":  fecha_ts,
                "intento_numero":        1,
                "motivo_fallo":          motivo,
                "estado":                "pendiente",
            })

    if nuevas_rows:
        hist = pd.concat([hist, pd.DataFrame(nuevas_rows)], ignore_index=True)

    _guardar_historial(hist, historial_path)
    logger.info(
        f"Historial actualizado: {len(df_ordenes_fallidas)} órdenes registradas como fallidas."
    )


def marcar_entregadas(
    numeros_orden: list[str],
    historial_path: Path = HISTORIAL_PATH,
) -> None:
    """
    Marca órdenes del historial como entregadas una vez confirmada la entrega.

    Parámetros
    ----------
    numeros_orden  : lista de IDs de orden confirmadas como entregadas
    historial_path : ruta del CSV de historial
    """
    hist = _cargar_historial(historial_path)
    if hist.empty:
        return

    mask = hist["numero_orden"].isin([str(n) for n in numeros_orden])
    hist.loc[mask, "estado"] = "entregado"
    _guardar_historial(hist, historial_path)
    logger.info(f"{mask.sum()} órdenes marcadas como entregadas en el historial.")


# =============================================================================
# CÁLCULO DE PENALIZACIÓN ACUMULADA
# =============================================================================

def _calcular_penalizacion(dias_retraso: int) -> float:
    """
    Calcula la penalización acumulada en CLP por días de retraso.

    Supuesto: cada día perdido equivale a HORAS_JORNADA horas fuera
    de la ventana de entrega, a PENALIZACION_CLP_POR_HORA.

    Parámetros
    ----------
    dias_retraso : número de días que lleva pendiente la orden (>= 0)

    Retorna
    -------
    Penalización total en CLP (0.0 si no hay retraso)
    """
    if dias_retraso <= 0:
        return 0.0
    return float(dias_retraso) * HORAS_JORNADA * PENALIZACION_CLP_POR_HORA


# =============================================================================
# LÓGICA PRINCIPAL DE PRIORIDAD
# =============================================================================

def _asignar_nivel(dias_retraso: int, es_reintento: bool) -> tuple[int, str]:
    """
    Determina el nivel de prioridad y su descripción textual.

    Retorna (nivel_prioridad, motivo_prioridad)
    """
    retrasado   = dias_retraso > 0
    incompleto  = es_reintento

    if retrasado and incompleto:
        return PRIORIDAD_RETRASADO_INC, "retrasado_incompleto"
    if retrasado:
        return PRIORIDAD_RETRASADO, "retrasado"
    if incompleto:
        return PRIORIDAD_INCOMPLETO, "incompleto"
    return PRIORIDAD_NORMAL, "normal"


def _enriquecer_con_prioridad(
    df: pd.DataFrame,
    fecha_op: date,
    pendientes_hist: dict,
) -> pd.DataFrame:
    """
    Agrega columnas de prioridad al DataFrame de órdenes.

    Parámetros
    ----------
    df              : DataFrame de órdenes (puede incluir órdenes del historial)
    fecha_op        : fecha de operación (hoy)
    pendientes_hist : dict {numero_orden: intento_numero} de órdenes en historial
    """
    df = df.copy()

    dias_retraso_lst     = []
    nivel_lst            = []
    motivo_lst           = []
    es_prioritario_lst   = []
    intento_lst          = []
    penalizacion_lst     = []

    for _, row in df.iterrows():
        orden_id = str(row["numero_orden"])

        # Calcular días de retraso respecto a la fecha de despacho programada
        fecha_despacho = pd.to_datetime(row["fecha_despacho"]).date()
        dias_retraso   = max(0, (fecha_op - fecha_despacho).days)

        # Verificar si tiene historial de intento previo
        intento_num   = pendientes_hist.get(orden_id, 0)
        es_reintento  = intento_num >= 1

        nivel, motivo = _asignar_nivel(dias_retraso, es_reintento)
        penalizacion  = _calcular_penalizacion(dias_retraso)

        dias_retraso_lst.append(dias_retraso)
        nivel_lst.append(nivel)
        motivo_lst.append(motivo)
        es_prioritario_lst.append(nivel > PRIORIDAD_NORMAL)
        intento_lst.append(max(intento_num, 1))
        penalizacion_lst.append(penalizacion)

    df["dias_retraso"]             = dias_retraso_lst
    df["nivel_prioridad"]          = nivel_lst
    df["motivo_prioridad"]         = motivo_lst
    df["es_prioritario"]           = es_prioritario_lst
    df["intento_numero"]           = intento_lst
    df["penalizacion_acumulada_clp"] = penalizacion_lst

    return df


def _incorporar_pendientes_historial(
    df_hoy: pd.DataFrame,
    df_hist_pendientes: pd.DataFrame,
    fecha_op: date,
) -> pd.DataFrame:
    """
    Fusiona las órdenes del día con las órdenes pendientes del historial
    que NO aparecen ya en df_hoy (evita duplicados).

    Las órdenes del historial se añaden con su fecha_despacho_original
    para que el cálculo de días de retraso sea correcto.
    """
    if df_hist_pendientes.empty:
        return df_hoy

    ordenes_hoy = set(df_hoy["numero_orden"].astype(str))

    # Solo tomar pendientes que no están ya programadas para hoy
    nuevas = df_hist_pendientes[
        ~df_hist_pendientes["numero_orden"].isin(ordenes_hoy)
    ].copy()

    if nuevas.empty:
        return df_hoy

    # Mapear columnas del historial al esquema de m1_ingesta
    nuevas = nuevas.rename(columns={"fecha_despacho_original": "fecha_despacho"})

    # Agregar columnas que puede no tener el historial
    for col in df_hoy.columns:
        if col not in nuevas.columns:
            nuevas[col] = None

    # Alinear columnas al esquema de df_hoy
    nuevas = nuevas[[c for c in df_hoy.columns if c in nuevas.columns]]

    logger.info(
        f"Se incorporan {len(nuevas)} órdenes pendientes del historial "
        f"al pool de hoy ({fecha_op})."
    )
    return pd.concat([df_hoy, nuevas], ignore_index=True)


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def procesar_prioridades(
    df_ordenes: pd.DataFrame,
    fecha_operacion: str | date | None = None,
    historial_path: Path = HISTORIAL_PATH,
    incluir_pendientes: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Orquesta la lógica de prioridad completa.

    Parámetros
    ----------
    df_ordenes        : DataFrame proveniente de m1_ingesta.cargar_ordenes_del_dia
    fecha_operacion   : fecha del día de operación. Si es None, se usa hoy.
    historial_path    : ruta del CSV de historial de entregas fallidas
    incluir_pendientes: si True, incorpora órdenes pendientes del historial
                        que no están en df_ordenes

    Retorna
    -------
    df_priorizado : DataFrame con columnas de prioridad agregadas,
                    ordenado por nivel_prioridad DESC, dias_retraso DESC, peso_kg DESC
    resumen       : dict con estadísticas de priorización
    """
    # 1. Resolver fecha de operación
    if fecha_operacion is None:
        fecha_op = date.today()
    else:
        fecha_op = pd.to_datetime(fecha_operacion).date()

    logger.info(f"Procesando prioridades para fecha de operación: {fecha_op}")

    if df_ordenes.empty:
        logger.warning("DataFrame de órdenes vacío. No hay nada que priorizar.")
        return df_ordenes, {}

    # 2. Cargar historial
    df_hist = _cargar_historial(historial_path)
    pendientes = df_hist[df_hist["estado"] == "pendiente"]

    # Construir lookup {numero_orden: intento_numero} para órdenes pendientes
    pendientes_dict: dict[str, int] = dict(
        zip(
            pendientes["numero_orden"].astype(str),
            pendientes["intento_numero"].astype(int),
        )
    )

    # 3. Incorporar órdenes pendientes del historial al pool del día
    df_pool = df_ordenes.copy()
    if incluir_pendientes and not pendientes.empty:
        df_pool = _incorporar_pendientes_historial(df_pool, pendientes, fecha_op)

    # 4. Asignar prioridades
    df_priorizado = _enriquecer_con_prioridad(df_pool, fecha_op, pendientes_dict)

    # 5. Ordenar: nivel DESC → días retraso DESC → peso DESC (más demanda primero)
    df_priorizado = df_priorizado.sort_values(
        by=["nivel_prioridad", "dias_retraso", "peso_kg"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # 6. Resumen
    resumen = _construir_resumen(df_priorizado, fecha_op)
    _imprimir_resumen(resumen)

    return df_priorizado, resumen


# =============================================================================
# UTILIDADES DE REPORTE
# =============================================================================

def _construir_resumen(df: pd.DataFrame, fecha_op: date) -> dict:
    """Genera estadísticas de priorización para logging y M5."""
    total = len(df)
    por_nivel = df["nivel_prioridad"].value_counts().to_dict()

    return {
        "fecha_operacion":        str(fecha_op),
        "total_ordenes":          total,
        "ordenes_prioritarias":   int(df["es_prioritario"].sum()),
        "ordenes_normales":       int((~df["es_prioritario"]).sum()),
        "por_nivel": {
            "normal":              por_nivel.get(PRIORIDAD_NORMAL, 0),
            "incompleto":          por_nivel.get(PRIORIDAD_INCOMPLETO, 0),
            "retrasado":           por_nivel.get(PRIORIDAD_RETRASADO, 0),
            "retrasado_incompleto": por_nivel.get(PRIORIDAD_RETRASADO_INC, 0),
        },
        "max_dias_retraso":       int(df["dias_retraso"].max()),
        "peso_total_kg":          round(df["peso_kg"].sum(), 2),
        "peso_prioritario_kg":    round(df.loc[df["es_prioritario"], "peso_kg"].sum(), 2),
        "penalizacion_total_clp": round(df["penalizacion_acumulada_clp"].sum(), 0),
        "exceden_capacidad":      int(df.get("excede_capacidad", pd.Series(False)).sum()),
    }


def _imprimir_resumen(resumen: dict) -> None:
    nivel = resumen["por_nivel"]
    logger.info(
        f"Prioridades asignadas — Total: {resumen['total_ordenes']} órdenes | "
        f"Normal: {nivel['normal']} | "
        f"Incompleto: {nivel['incompleto']} | "
        f"Retrasado: {nivel['retrasado']} | "
        f"Retrasado+Inc: {nivel['retrasado_incompleto']}"
    )
    if resumen["penalizacion_total_clp"] > 0:
        logger.warning(
            f"Penalización acumulada estimada: "
            f"${resumen['penalizacion_total_clp']:,.0f} CLP"
        )


# =============================================================================
# EJECUCIÓN DIRECTA (demo)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from modulos.m1_ingesta import cargar_ordenes_del_dia

    fecha_op  = sys.argv[1] if len(sys.argv) > 1 else "2026-12-03"
    sep = "=" * 60

    print(f"\n{sep}")
    print(f"  MODULO 3 - Logica de prioridad")
    print(f"  Fecha de operacion: {fecha_op}")
    print(f"{sep}\n")

    # Cargar órdenes del día desde M1
    df_ordenes = cargar_ordenes_del_dia(fecha_op)
    if df_ordenes.empty:
        print("Sin ordenes para esta fecha.")
        sys.exit(0)

    # Procesar prioridades
    df_prio, resumen = procesar_prioridades(df_ordenes, fecha_operacion=fecha_op)

    # Mostrar resultados
    cols_mostrar = [
        "numero_orden", "nombre_cliente", "peso_kg",
        "nivel_prioridad", "motivo_prioridad",
        "dias_retraso", "intento_numero", "penalizacion_acumulada_clp",
    ]
    print(f"Ordenes priorizadas (primeras 10):\n")
    print(df_prio[cols_mostrar].head(10).to_string(index=False))

    print(f"\n{'-'*60}")
    print(f"  Total ordenes           : {resumen['total_ordenes']}")
    print(f"  Prioritarias            : {resumen['ordenes_prioritarias']}")
    print(f"  Normales                : {resumen['ordenes_normales']}")
    print(f"  Max dias retraso        : {resumen['max_dias_retraso']}")
    print(f"  Peso total              : {resumen['peso_total_kg']:.1f} kg")
    print(f"  Peso prioritario        : {resumen['peso_prioritario_kg']:.1f} kg")
    print(f"  Penalizacion acumulada  : ${resumen['penalizacion_total_clp']:,.0f} CLP")
    print(f"  Exceden capacidad       : {resumen['exceden_capacidad']}")
    print(f"{sep}\n")

    # --- Demo: simular registro de una entrega fallida ---
    if len(df_prio) >= 3:
        print("Demo: registrando las primeras 2 ordenes como fallidas...\n")
        registrar_entregas_fallidas(
            df_prio.head(2),
            fecha_intento=fecha_op,
            motivo="ausente",
        )
        print("Historial actualizado. Ejecuta nuevamente para ver el efecto.")
    print(f"{sep}\n")
