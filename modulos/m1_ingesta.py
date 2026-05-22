# =============================================================================
# MÓDULO 1 — Ingesta y limpieza de datos
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Responsabilidad:
#   - Leer ventas (CSV), detalle pedidos y catálogo (Excel)
#   - Normalizar y limpiar datos sucios sin interrumpir ejecución
#   - Filtrar órdenes por fecha de despacho solicitada
#   - Calcular peso y volumen total por orden
#   - Retornar DataFrame limpio listo para geocodificación (Módulo 2)
# =============================================================================

import re
import logging
import pandas as pd
from pathlib import Path
from datetime import date

# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M1-Ingesta] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rutas por defecto (relativas al directorio raíz del proyecto)
# ---------------------------------------------------------------------------
_BASE = Path(__file__).resolve().parent.parent / "datos_ultima_milla"

RUTA_VENTAS   = _BASE / "ventas_ficticias_santiago_202612.csv"
RUTA_DETALLE  = _BASE / "detalle_pedidos_santiago_202612.xlsx"
RUTA_CATALOGO = _BASE / "catalogo_productos.xlsx"


# =============================================================================
# FUNCIONES AUXILIARES DE LIMPIEZA
# =============================================================================

def _normalizar_rut(rut: str) -> str:
    """
    Convierte cualquier formato de RUT a la forma canónica sin puntos ni espacios.
    Ejemplos:
        '17.313.403-1'  →  '17313403-1'
        '7941056 - 6'   →  '7941056-6'
        '14512240-4'    →  '14512240-4'
    Retorna el RUT original si no puede normalizarlo.
    """

    if not isinstance(rut, str):
        return str(rut)
    rut = rut.strip().upper()
    # Eliminar puntos y espacios alrededor del guión
    rut = re.sub(r'[\.\s]', '', rut)
    # Asegurar que haya exactamente un guión antes del dígito verificador
    rut = re.sub(r'-+', '-', rut)
    return rut


def _limpiar_direccion(direccion: str) -> str:
    """
    Limpieza básica de texto de dirección:
    - Elimina espacios dobles
    - Capitaliza correctamente
    - Elimina caracteres de control
    """

    if not isinstance(direccion, str):
        return ""
    direccion = re.sub(r'\s+', ' ', direccion).strip()
    return direccion.title()


def _validar_peso(peso: float, orden: str, capacidad_vehiculo: float) -> float:
    """
    Advierte si el peso de una orden supera la capacidad del vehículo.
    Retorna el peso sin modificarlo (la decisión de splitear la toma el optimizador).
    """

    if peso <= 0:
        logger.warning(f"Orden {orden}: peso {peso:.3f} kg inválido (≤ 0). Se usará 0.")
        return 0.0
    if peso > capacidad_vehiculo:
        logger.warning(
            f"Orden {orden}: peso {peso:.2f} kg supera capacidad del vehículo "
            f"({capacidad_vehiculo} kg). Requiere tratamiento especial en optimizador."
        )
    return float(peso)


# =============================================================================
# FUNCIONES PRINCIPALES DE CARGA
# =============================================================================

def cargar_ventas(ruta: Path = RUTA_VENTAS) -> pd.DataFrame:
    """
    Lee el CSV de ventas y aplica limpieza básica.

    Retorna DataFrame con columnas estandarizadas:
        rut, nombre_cliente, direccion, fecha_pedido, numero_orden,
        monto_pedido, fecha_despacho
    """
    logger.info(f"Leyendo ventas desde: {ruta}")
    try:
        df = pd.read_csv(ruta, encoding="utf-8-sig", dtype=str)
    except FileNotFoundError:
        logger.error(f"Archivo no encontrado: {ruta}")
        raise

    # Renombrar columnas a nombres internos consistentes
    df.columns = [c.strip() for c in df.columns]
    col_map = {
        "RUT":                          "rut",
        "Nombre cliente":               "nombre_cliente",
        "Dirección cliente":            "direccion",
        "Fecha de Pedido":              "fecha_pedido",
        "Número de Orden":              "numero_orden",
        "Monto Pedido":                 "monto_pedido",
        "Fecha de despacho Solicitada": "fecha_despacho",
    }
    df = df.rename(columns=col_map)

    # Verificar columnas esperadas
    faltantes = [c for c in col_map.values() if c not in df.columns]
    if faltantes:
        logger.error(f"Columnas faltantes en ventas: {faltantes}")
        raise ValueError(f"Archivo de ventas incompleto. Columnas faltantes: {faltantes}")

    filas_antes = len(df)

    # Eliminar filas sin número de orden (clave primaria)
    df = df.dropna(subset=["numero_orden"])
    df["numero_orden"] = df["numero_orden"].str.strip()
    eliminadas = filas_antes - len(df)
    if eliminadas > 0:
        logger.warning(f"Se eliminaron {eliminadas} filas sin número de orden.")

    # Limpiar y normalizar campos
    df["rut"]           = df["rut"].apply(_normalizar_rut)
    df["nombre_cliente"] = df["nombre_cliente"].str.strip()
    df["direccion"]     = df["direccion"].apply(_limpiar_direccion)

    # Parsear fechas — filas con fecha inválida se descartan con advertencia
    for col_fecha in ["fecha_pedido", "fecha_despacho"]:
        df[col_fecha] = pd.to_datetime(df[col_fecha], errors="coerce")
        invalidas = df[col_fecha].isna().sum()
        if invalidas > 0:
            logger.warning(f"Columna '{col_fecha}': {invalidas} fechas inválidas → se descartarán.")
        df = df.dropna(subset=[col_fecha])

    # Monto como numérico
    df["monto_pedido"] = pd.to_numeric(df["monto_pedido"], errors="coerce").fillna(0.0)

    logger.info(f"Ventas cargadas: {len(df)} órdenes válidas.")
    return df.reset_index(drop=True)


def cargar_detalle(ruta: Path = RUTA_DETALLE) -> pd.DataFrame:
    """
    Lee el Excel de detalle de pedidos.

    Retorna DataFrame con peso y volumen total por orden:
        numero_orden, peso_kg, volumen_m3, n_skus, n_unidades
    """
    logger.info(f"Leyendo detalle de pedidos desde: {ruta}")
    try:
        df = pd.read_excel(ruta, dtype={"Número de Orden": str})
    except FileNotFoundError:
        logger.error(f"Archivo no encontrado: {ruta}")
        raise

    df.columns = [c.strip() for c in df.columns]
    col_map = {
        "Número de Orden":    "numero_orden",
        "SKU":                "sku",
        "Descripción SKU":    "descripcion_sku",
        "Cantidad":           "cantidad",
        "Peso_total_kg":      "peso_total_kg",
        "Volumen_total_m3":   "volumen_total_m3",
    }
    df = df.rename(columns=col_map)

    faltantes = [c for c in ["numero_orden", "peso_total_kg", "volumen_total_m3"] if c not in df.columns]
    if faltantes:
        raise ValueError(f"Columnas faltantes en detalle: {faltantes}")

    df["numero_orden"]   = df["numero_orden"].str.strip()
    df["peso_total_kg"]  = pd.to_numeric(df["peso_total_kg"],  errors="coerce").fillna(0.0)
    df["volumen_total_m3"] = pd.to_numeric(df["volumen_total_m3"], errors="coerce").fillna(0.0)
    df["cantidad"]       = pd.to_numeric(df.get("cantidad", 0), errors="coerce").fillna(0)

    # Agregar por orden
    resumen = df.groupby("numero_orden", as_index=False).agg(
        peso_kg    =("peso_total_kg",   "sum"),
        volumen_m3 =("volumen_total_m3","sum"),
        n_skus     =("sku",             "nunique"),
        n_unidades =("cantidad",        "sum"),
    )

    logger.info(f"Detalle cargado: {len(resumen)} órdenes con peso/volumen agregados.")
    return resumen


def cargar_catalogo(ruta: Path = RUTA_CATALOGO) -> pd.DataFrame:
    """
    Lee el catálogo de productos.
    Retorna DataFrame con columnas: sku, descripcion, peso_unitario_kg, volumen_unitario_m3, tipo_embalaje
    """
    logger.info(f"Leyendo catálogo desde: {ruta}")
    try:
        df = pd.read_excel(ruta)
    except FileNotFoundError:
        logger.error(f"Archivo no encontrado: {ruta}")
        raise

    df.columns = [c.strip() for c in df.columns]
    col_map = {
        "SKU":                    "sku",
        "Descripción SKU":        "descripcion",
        "Peso_unitario_kg":       "peso_unitario_kg",
        "Volumen_unitario_m3":    "volumen_unitario_m3",
        "Tipo_embalaje":          "tipo_embalaje",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    logger.info(f"Catálogo cargado: {len(df)} SKUs.")
    return df


# =============================================================================
# FUNCIÓN PRINCIPAL: CARGAR ÓRDENES DEL DÍA
# =============================================================================

def cargar_ordenes_del_dia(
    fecha_despacho: str | date,
    ruta_ventas:   Path = RUTA_VENTAS,
    ruta_detalle:  Path = RUTA_DETALLE,
    capacidad_vehiculo: float = 500.0,
) -> pd.DataFrame:
    """
    Carga y combina las órdenes cuya fecha de despacho coincide con `fecha_despacho`.

    Parámetros
    ----------
    fecha_despacho      : str 'YYYY-MM-DD' o datetime.date
    ruta_ventas         : ruta al CSV de ventas
    ruta_detalle        : ruta al Excel de detalle de pedidos
    capacidad_vehiculo  : kg máx. del vehículo (para advertencias)

    Retorna
    -------
    DataFrame con columnas:
        numero_orden, rut, nombre_cliente, direccion,
        fecha_pedido, fecha_despacho, monto_pedido,
        peso_kg, volumen_m3, n_skus, n_unidades,
        excede_capacidad   ← True si peso > capacidad_vehiculo
    """
    fecha = pd.to_datetime(fecha_despacho).date()
    logger.info(f"Cargando órdenes para fecha de despacho: {fecha}")

    # 1. Cargar archivos fuente
    df_ventas  = cargar_ventas(ruta_ventas)
    df_detalle = cargar_detalle(ruta_detalle)

    # 2. Filtrar por fecha de despacho
    df_dia = df_ventas[df_ventas["fecha_despacho"].dt.date == fecha].copy()
    logger.info(f"Órdenes en fecha {fecha}: {len(df_dia)}")

    if df_dia.empty:
        logger.warning(f"No se encontraron órdenes para la fecha {fecha}.")
        return pd.DataFrame()

    # 3. Join con detalle (peso y volumen)
    df_dia = df_dia.merge(df_detalle, on="numero_orden", how="left")

    sin_peso = df_dia["peso_kg"].isna().sum()
    if sin_peso > 0:
        logger.warning(
            f"{sin_peso} órdenes no tienen detalle de peso. "
            "Se asignará peso 0 — revisar integridad de datos."
        )
    df_dia["peso_kg"]    = df_dia["peso_kg"].fillna(0.0)
    df_dia["volumen_m3"] = df_dia["volumen_m3"].fillna(0.0)
    df_dia["n_skus"]     = df_dia["n_skus"].fillna(0).astype(int)
    df_dia["n_unidades"] = df_dia["n_unidades"].fillna(0).astype(int)

    # 4. Validar pesos individualmente
    df_dia["peso_kg"] = df_dia.apply(
        lambda r: _validar_peso(r["peso_kg"], r["numero_orden"], capacidad_vehiculo),
        axis=1
    )

    # 5. Flag: orden que supera capacidad del vehículo
    df_dia["excede_capacidad"] = df_dia["peso_kg"] > capacidad_vehiculo

    n_exceden = df_dia["excede_capacidad"].sum()
    if n_exceden > 0:
        logger.warning(
            f"{n_exceden} orden(es) superan la capacidad del vehículo ({capacidad_vehiculo} kg). "
            "Requieren tratamiento especial (split o vehículo dedicado)."
        )

    # 6. Ordenar por peso descendente (prioridad de asignación tentativa)
    df_dia = df_dia.sort_values("peso_kg", ascending=False).reset_index(drop=True)

    logger.info(
        f"Ingesta completa — {len(df_dia)} órdenes | "
        f"Peso total: {df_dia['peso_kg'].sum():.1f} kg | "
        f"Exceden capacidad: {n_exceden}"
    )

    return df_dia


# =============================================================================
# EJECUCIÓN DIRECTA (demo / test rápido)
# =============================================================================

if __name__ == "__main__":
    import sys

    fecha = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  MODULO 1 - Ingesta de datos")
    print(f"  Fecha de despacho: {fecha}")
    print(f"{sep}\n")

    df = cargar_ordenes_del_dia(fecha)

    if df.empty:
        print("Sin ordenes para esta fecha.")
        sys.exit(0)

    print(f"\nPrimeras 5 ordenes del dia:\n")
    print(df[["numero_orden", "nombre_cliente", "direccion", "peso_kg", "excede_capacidad"]].head(5).to_string(index=False))

    print(f"\n{'-'*60}")
    print(f"  Total ordenes          : {len(df)}")
    print(f"  Peso total             : {df['peso_kg'].sum():.1f} kg")
    print(f"  Peso promedio/orden    : {df['peso_kg'].mean():.1f} kg")
    print(f"  Ordenes > capacidad    : {df['excede_capacidad'].sum()}")
    print(f"  Clientes unicos        : {df['rut'].nunique()}")
    print(f"{sep}\n")
