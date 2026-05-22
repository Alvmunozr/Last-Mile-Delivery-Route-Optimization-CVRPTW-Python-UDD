#!/usr/bin/env python3
"""
Generador de instancias de prueba para CVRPTW - Distribución última milla Santiago RM.
Genera archivos CSV compatibles con el pipeline de ingesta (m1_ingesta.py).
"""

import os
import math
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Tuple, Optional, Dict, Any

# =============================================================================
# CONSTANTES POR DEFECTO
# =============================================================================
DEPOSITO_DEFAULT = (-33.4569, -70.6483)
BBOX_DEFAULT = {"lat_min": -33.60, "lat_max": -33.35, "lon_min": -70.78, "lon_max": -70.52}
CAPACIDAD_VEHICULO = 750  # kg
JORNADA_INICIO = 540      # 9:00 en minutos
JORNADA_FIN = 1140         # 19:00 en minutos
SERVICIO_DEFAULT = 15      # minutos
ANCHO_VENTANAS = {"estrechas": 120, "medianas": 240, "amplias": 360}

# Direcciones reales de Santiago para generar datos realistas
CALLES_SANTIAGO = [
    "Av. Libertador Bernardo O'Higgins", "Av. Providencia", "Av. Apoquindo",
    "Av. Vicuña Mackenna", "Av. Irarrázaval", "Av. Matta", "Av. Grecia",
    "Av. Independencia", "Av. Recoleta", "Av. La Florida", "Av. Concha y Toro",
    "Av. Pedro de Valdivia", "Av. Tobalaba", "Av. Los Leones", "Av. Bilbao",
    "Av. Departamental", "Av. Walker Martínez", "Av. Américo Vespucio",
    "Av. José Miguel Carrera", "Av. Pajaritos", "Av. Las Rejas",
    "Av. General Velásquez", "Av. Dorsal", "Av. Quilín", "Av. Marathon",
    "Av. Macul", "Av. Ossa", "Av. Príncipe de Gales", "Av. Colón",
    "Av. Vitacura", "Av. Kennedy", "Av. Las Condes", "Av. Manquehue",
    "Av. El Bosque", "Av. Santa Rosa", "Av. Lo Ovalle", "Av. Cisterna",
    "Av. José Arrieta", "Av. Larraín", "Av. Rodrigo de Araya",
]

COMUNAS_SANTIAGO = [
    "Santiago", "Providencia", "Ñuñoa", "La Florida", "Maipú",
    "Las Condes", "Puente Alto", "San Bernardo", "La Reina", "Peñalolén",
    "Macul", "San Miguel", "La Cisterna", "Estación Central", "Quinta Normal",
    "Recoleta", "Independencia", "Conchalí", "Huechuraba", "Renca",
    "Cerro Navia", "Lo Prado", "Pudahuel", "Lo Espejo", "Pedro Aguirre Cerda",
    "San Joaquín", "La Granja", "El Bosque", "San Ramón", "La Pintana",
    "Vitacura", "Lo Barnechea",
]

NOMBRES = [
    "Carlos", "María", "Juan", "Ana", "Pedro", "Sofía", "Diego", "Valentina",
    "Andrés", "Camila", "Felipe", "Fernanda", "Sebastián", "Catalina", "Matías",
    "Javiera", "Nicolás", "Francisca", "Tomás", "Constanza", "José", "Daniela",
    "Gabriel", "Martina", "Alejandro", "Isidora", "Vicente", "Antonia", "Rodrigo",
    "Florencia", "Ignacio", "Amanda", "Benjamín", "Bárbara", "Maximiliano", "Emilia",
]

APELLIDOS = [
    "González", "Muñoz", "Rojas", "Díaz", "Pérez", "Soto", "Contreras",
    "Silva", "Martínez", "Sepúlveda", "Morales", "Rodríguez", "López",
    "Fuentes", "Hernández", "García", "Garrido", "Bravo", "Reyes", "Núñez",
    "Jara", "Vera", "Torres", "Araya", "Flores", "Espinoza", "Valenzuela",
    "Tapia", "Figueroa", "Cortés", "Castro", "Carrasco", "Ramírez", "Vargas",
]


# =============================================================================
# GENERACIÓN DE COORDENADAS
# =============================================================================
def generar_coordenadas_uniforme(
    n: int, rng: np.random.Generator, bbox: Dict[str, float]
) -> List[Tuple[float, float]]:
    """Genera n coordenadas uniformes dentro del bounding box."""
    lats = rng.uniform(bbox["lat_min"], bbox["lat_max"], n)
    lons = rng.uniform(bbox["lon_min"], bbox["lon_max"], n)
    return list(zip(lats.tolist(), lons.tolist()))


def generar_coordenadas_cluster(
    n: int,
    rng: np.random.Generator,
    bbox: Dict[str, float],
    n_clusters: int = 5,
    radio_km: float = 2.0,
) -> List[Tuple[float, float]]:
    """Genera n coordenadas agrupadas en clusters con dispersión gaussiana."""
    # Generar centros de clusters dentro del bbox
    centros_lat = rng.uniform(bbox["lat_min"] + 0.02, bbox["lat_max"] - 0.02, n_clusters)
    centros_lon = rng.uniform(bbox["lon_min"] + 0.02, bbox["lon_max"] - 0.02, n_clusters)

    # Conversión aproximada: 1° lat ≈ 111 km, 1° lon ≈ 85 km en Santiago
    sigma_lat = radio_km / 111.0
    sigma_lon = radio_km / 85.0

    coords = []
    asignaciones = rng.integers(0, n_clusters, n)
    for i in range(n):
        c = asignaciones[i]
        lat = rng.normal(centros_lat[c], sigma_lat)
        lon = rng.normal(centros_lon[c], sigma_lon)
        # Truncar al bbox
        lat = max(bbox["lat_min"], min(bbox["lat_max"], lat))
        lon = max(bbox["lon_min"], min(bbox["lon_max"], lon))
        coords.append((float(lat), float(lon)))
    return coords


def generar_coordenadas_mixta(
    n: int,
    rng: np.random.Generator,
    bbox: Dict[str, float],
    pct_aleatorio: float = 0.3,
    n_clusters: int = 5,
    radio_km: float = 2.0,
) -> List[Tuple[float, float]]:
    """Genera coordenadas mixtas: parte uniforme, parte clusterizada."""
    n_uniforme = max(1, int(n * pct_aleatorio))
    n_cluster = n - n_uniforme
    coords = generar_coordenadas_uniforme(n_uniforme, rng, bbox)
    if n_cluster > 0:
        coords += generar_coordenadas_cluster(n_cluster, rng, bbox, n_clusters, radio_km)
    rng.shuffle(coords)
    return coords


def generar_coordenadas(
    n: int,
    rng: np.random.Generator,
    bbox: Dict[str, float],
    distribucion: str = "uniforme",
    pct_aleatorio: float = 0.3,
    n_clusters: int = 5,
    radio_km: float = 2.0,
) -> List[Tuple[float, float]]:
    """Función dispatcher para generación de coordenadas."""
    if distribucion == "uniforme":
        return generar_coordenadas_uniforme(n, rng, bbox)
    elif distribucion == "clusterizada":
        return generar_coordenadas_cluster(n, rng, bbox, n_clusters, radio_km)
    elif distribucion == "mixta":
        return generar_coordenadas_mixta(n, rng, bbox, pct_aleatorio, n_clusters, radio_km)
    else:
        raise ValueError(f"Distribución no válida: {distribucion}")


# =============================================================================
# GENERACIÓN DE DEMANDAS
# =============================================================================
def generar_demandas(
    n: int,
    rng: np.random.Generator,
    rango: Tuple[float, float] = (10, 200),
    distribucion_demanda: str = "uniforme",
    capacidad: float = CAPACIDAD_VEHICULO,
) -> np.ndarray:
    """Genera demandas en kg, garantizando que ninguna exceda la capacidad."""
    d_min, d_max = rango
    d_max = min(d_max, capacidad)  # Nunca superar capacidad del vehículo
    if distribucion_demanda == "uniforme":
        demandas = rng.uniform(d_min, d_max, n)
    elif distribucion_demanda == "normal":
        media = (d_min + d_max) / 2
        sigma = (d_max - d_min) / 4
        demandas = rng.normal(media, sigma, n)
        demandas = np.clip(demandas, d_min, d_max)
    else:
        raise ValueError(f"Distribución de demanda no válida: {distribucion_demanda}")
    return np.round(demandas, 2)


# =============================================================================
# GENERACIÓN DE VENTANAS DE TIEMPO
# =============================================================================
def generar_ventanas(
    n: int,
    rng: np.random.Generator,
    tipo: str = "medianas",
    jornada_inicio: int = JORNADA_INICIO,
    jornada_fin: int = JORNADA_FIN,
) -> List[Tuple[int, int]]:
    """Genera ventanas de tiempo dentro de la jornada operativa."""
    ventanas = []
    for i in range(n):
        # Determinar ancho según tipo
        if tipo == "mixtas":
            t = rng.choice(["estrechas", "medianas", "amplias"])
            ancho = ANCHO_VENTANAS[t]
        else:
            ancho = ANCHO_VENTANAS[tipo]

        # Centro aleatorio dentro de la jornada
        centro = rng.integers(jornada_inicio, jornada_fin + 1)
        a_i = max(jornada_inicio, centro - ancho // 2)
        b_i = min(jornada_fin, centro + ancho // 2)
        # Asegurar ancho mínimo razonable
        if b_i - a_i < 60:
            b_i = min(jornada_fin, a_i + 60)
        ventanas.append((int(a_i), int(b_i)))
    return ventanas


# =============================================================================
# GENERACIÓN DE DATOS FICTICIOS
# =============================================================================
def generar_rut(rng: np.random.Generator) -> str:
    """Genera un RUT ficticio con formato XX.XXX.XXX-X."""
    num = rng.integers(5_000_000, 25_000_000)
    s = str(num)
    formateado = f"{s[:-6]}.{s[-6:-3]}.{s[-3:]}"
    dv = rng.choice(list("0123456789K"))
    return f"{formateado}-{dv}"


def generar_nombre(rng: np.random.Generator) -> str:
    """Genera un nombre ficticio combinando nombre + apellido."""
    nombre = rng.choice(NOMBRES)
    ap1 = rng.choice(APELLIDOS)
    ap2 = rng.choice(APELLIDOS)
    return f"{nombre} {ap1} {ap2}"


def generar_direccion(rng: np.random.Generator, comuna: Optional[str] = None) -> str:
    """Genera una dirección ficticia pero verosímil en Santiago."""
    calle = rng.choice(CALLES_SANTIAGO)
    numero = rng.integers(100, 9999)
    if comuna is None:
        comuna = rng.choice(COMUNAS_SANTIAGO)
    return f"{calle} {numero}, {comuna}"


# =============================================================================
# VALIDACIONES
# =============================================================================
def validar_instancia(
    coordenadas: List[Tuple[float, float]],
    demandas: np.ndarray,
    ventanas: List[Tuple[int, int]],
    bbox: Dict[str, float],
    capacidad: float = CAPACIDAD_VEHICULO,
    jornada_inicio: int = JORNADA_INICIO,
    jornada_fin: int = JORNADA_FIN,
) -> bool:
    """Valida coherencia de la instancia generada."""
    # 1. Ninguna demanda excede capacidad
    if np.any(demandas > capacidad):
        print("ERROR: Hay demandas que exceden la capacidad del vehículo.")
        return False

    # 2. Coordenadas dentro del bbox
    for lat, lon in coordenadas:
        if not (bbox["lat_min"] <= lat <= bbox["lat_max"]):
            print(f"ERROR: Latitud {lat} fuera del bbox.")
            return False
        if not (bbox["lon_min"] <= lon <= bbox["lon_max"]):
            print(f"ERROR: Longitud {lon} fuera del bbox.")
            return False

    # 3. Ventanas dentro de la jornada
    for a_i, b_i in ventanas:
        if a_i < jornada_inicio or b_i > jornada_fin or a_i >= b_i:
            print(f"ERROR: Ventana [{a_i}, {b_i}] inválida.")
            return False

    # 4. Factibilidad de flota (al menos se puede asignar con vehículos suficientes)
    demanda_total = demandas.sum()
    vehiculos_min = math.ceil(demanda_total / capacidad)
    if vehiculos_min < 1:
        print("ERROR: Demanda total es cero.")
        return False

    return True


# =============================================================================
# GENERACIÓN DE ARCHIVOS CSV
# =============================================================================
def generar_archivos_instancia(
    instancia_id: str,
    n_clientes: int,
    coordenadas: List[Tuple[float, float]],
    demandas: np.ndarray,
    ventanas: List[Tuple[int, int]],
    rng: np.random.Generator,
    directorio: str = "instancias/",
    fecha_pedido: Optional[datetime] = None,
    factor_volumen: float = 0.004,
) -> Tuple[str, str]:
    """Genera los dos archivos CSV de la instancia."""
    if fecha_pedido is None:
        fecha_pedido = datetime(2025, 6, 15)

    fecha_despacho = fecha_pedido + timedelta(days=1)

    # Generar datos de clientes
    ordenes = [f"ORD-{i+1:04d}" for i in range(n_clientes)]
    ruts = [generar_rut(rng) for _ in range(n_clientes)]
    nombres = [generar_nombre(rng) for _ in range(n_clientes)]
    direcciones = [generar_direccion(rng) for _ in range(n_clientes)]
    montos = rng.integers(15000, 500001, n_clientes)

    # Archivo 1: ventas
    df_ventas = pd.DataFrame({
        "rut": ruts,
        "nombre_cliente": nombres,
        "direccion": direcciones,
        "fecha_pedido": [fecha_pedido.strftime("%Y-%m-%d")] * n_clientes,
        "numero_orden": ordenes,
        "monto_pedido": montos,
        "fecha_despacho": [fecha_despacho.strftime("%Y-%m-%d")] * n_clientes,
    })

    # Archivo 2: detalle
    volumenes = np.round(demandas * factor_volumen, 4)
    df_detalle = pd.DataFrame({
        "numero_orden": ordenes,
        "peso_total_kg": demandas,
        "volumen_total_m3": volumenes,
    })

    os.makedirs(directorio, exist_ok=True)
    path_ventas = os.path.join(directorio, f"ventas_instancia_{instancia_id}.csv")
    path_detalle = os.path.join(directorio, f"detalle_instancia_{instancia_id}.csv")
    df_ventas.to_csv(path_ventas, index=False)
    df_detalle.to_csv(path_detalle, index=False)

    # Guardar coordenadas y ventanas en archivo auxiliar para el solver
    df_geo = pd.DataFrame({
        "numero_orden": ordenes,
        "latitud": [c[0] for c in coordenadas],
        "longitud": [c[1] for c in coordenadas],
        "ventana_inicio_min": [v[0] for v in ventanas],
        "ventana_fin_min": [v[1] for v in ventanas],
    })
    path_geo = os.path.join(directorio, f"geo_instancia_{instancia_id}.csv")
    df_geo.to_csv(path_geo, index=False)

    return path_ventas, path_detalle


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================
def generar_instancias(
    cantidad: int = 5,
    clientes: Optional[List[int]] = None,
    seed_base: int = 42,
    distribucion: str = "mixta",
    pct_aleatorio: float = 0.3,
    n_clusters: int = 5,
    radio_km: float = 2.0,
    rango_demanda: Tuple[float, float] = (10, 200),
    distribucion_demanda: str = "uniforme",
    tipo_ventanas: str = "medianas",
    directorio_salida: str = "instancias/",
    bbox: Optional[Dict[str, float]] = None,
    deposito: Tuple[float, float] = DEPOSITO_DEFAULT,
    capacidad: float = CAPACIDAD_VEHICULO,
    jornada_inicio: int = JORNADA_INICIO,
    jornada_fin: int = JORNADA_FIN,
    tiempo_servicio: int = SERVICIO_DEFAULT,
    factor_saturacion: float = 0.85,
    factor_volumen: float = 0.004,
    fecha_pedido: Optional[datetime] = None,
) -> None:
    """
    Genera un conjunto de instancias CVRPTW y sus archivos CSV.

    Parámetros:
        cantidad: número de instancias a generar.
        clientes: lista con número de clientes por instancia. Si None, se usa [10]*cantidad.
        seed_base: semilla base; cada instancia usa seed_base + i.
        distribucion: 'uniforme', 'clusterizada' o 'mixta'.
        pct_aleatorio: porcentaje aleatorio en distribución mixta.
        n_clusters: cantidad de clusters para distribuciones clusterizada/mixta.
        radio_km: radio de dispersión de cada cluster en km.
        rango_demanda: (min_kg, max_kg) para demandas.
        distribucion_demanda: 'uniforme' o 'normal'.
        tipo_ventanas: 'estrechas', 'medianas', 'amplias' o 'mixtas'.
        directorio_salida: carpeta donde guardar archivos.
        bbox: bounding box geográfico.
        deposito: coordenadas (lat, lon) del depósito.
        capacidad: capacidad del vehículo en kg.
        jornada_inicio: inicio de jornada en minutos desde medianoche.
        jornada_fin: fin de jornada en minutos desde medianoche.
        tiempo_servicio: tiempo de servicio por cliente en minutos.
        factor_saturacion: ratio demanda_total / (capacidad * n_vehiculos_estimados).
        factor_volumen: factor de conversión kg -> m3.
        fecha_pedido: fecha base para los pedidos.
    """
    if bbox is None:
        bbox = BBOX_DEFAULT.copy()
    if clientes is None:
        clientes = [10] * cantidad
    if len(clientes) != cantidad:
        raise ValueError(f"La lista 'clientes' debe tener {cantidad} elementos, tiene {len(clientes)}.")

    os.makedirs(directorio_salida, exist_ok=True)
    registros_metadata = []

    print(f"{'='*60}")
    print(f"  Generador de instancias CVRPTW — Santiago RM")
    print(f"{'='*60}")
    print(f"  Instancias a generar : {cantidad}")
    print(f"  Distribución espacial: {distribucion}")
    print(f"  Tipo de ventanas     : {tipo_ventanas}")
    print(f"  Rango de demanda     : {rango_demanda} kg")
    print(f"  Capacidad vehículo   : {capacidad} kg")
    print(f"  Directorio salida    : {directorio_salida}")
    print(f"{'='*60}\n")

    for i in range(cantidad):
        seed_i = seed_base + i
        rng = np.random.default_rng(seed_i)
        n = clientes[i]
        inst_id = f"{n}c_s{seed_i}"

        print(f"  [{i+1}/{cantidad}] Generando instancia '{inst_id}' — {n} clientes, seed={seed_i}")

        # 1. Coordenadas
        coords = generar_coordenadas(
            n, rng, bbox, distribucion, pct_aleatorio, n_clusters, radio_km
        )

        # 2. Demandas (ajustadas opcionalmente por factor de saturación)
        demandas = generar_demandas(n, rng, rango_demanda, distribucion_demanda, capacidad)

        # Ajustar demandas según factor de saturación si se desea
        # demanda_total_objetivo = factor_saturacion * capacidad * ceil(n * media_demanda / capacidad)
        # Se mantiene generación directa; el factor_saturacion se reporta en metadata

        # 3. Ventanas de tiempo
        ventanas = generar_ventanas(n, rng, tipo_ventanas, jornada_inicio, jornada_fin)

        # 4. Validación
        ok = validar_instancia(coords, demandas, ventanas, bbox, capacidad, jornada_inicio, jornada_fin)
        if not ok:
            print(f"    ⚠ Instancia '{inst_id}' no pasó validación. Reintentando...")
            continue

        # 5. Generar archivos
        generar_archivos_instancia(
            inst_id, n, coords, demandas, ventanas, rng,
            directorio_salida, fecha_pedido, factor_volumen
        )

        # 6. Estadísticas
        demanda_total = demandas.sum()
        vehiculos_est = math.ceil(demanda_total / capacidad)
        saturacion_real = demanda_total / (vehiculos_est * capacidad)

        print(f"    ✓ Demanda total: {demanda_total:.1f} kg | "
              f"Vehículos estimados: {vehiculos_est} | "
              f"Saturación: {saturacion_real:.1%}")

        # 7. Metadata
        registros_metadata.append({
            "id": inst_id,
            "semilla": seed_i,
            "n_clientes": n,
            "distribucion_espacial": distribucion,
            "rango_demanda_min": rango_demanda[0],
            "rango_demanda_max": rango_demanda[1],
            "distribucion_demanda": distribucion_demanda,
            "tipo_ventanas": tipo_ventanas,
            "n_clusters": n_clusters if distribucion != "uniforme" else 0,
            "pct_aleatorio": pct_aleatorio if distribucion == "mixta" else None,
            "radio_km": radio_km,
            "capacidad_vehiculo": capacidad,
            "jornada_inicio": jornada_inicio,
            "jornada_fin": jornada_fin,
            "tiempo_servicio": tiempo_servicio,
            "factor_saturacion_config": factor_saturacion,
            "saturacion_real": round(saturacion_real, 4),
            "demanda_total_kg": round(demanda_total, 2),
            "vehiculos_estimados": vehiculos_est,
            "deposito_lat": deposito[0],
            "deposito_lon": deposito[1],
            "fecha_generacion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    # Guardar metadata
    df_meta = pd.DataFrame(registros_metadata)
    path_meta = os.path.join(directorio_salida, "metadata_instancias.csv")
    df_meta.to_csv(path_meta, index=False)
    print(f"\n  ✓ Metadata guardada en: {path_meta}")
    print(f"  ✓ Generación completada. {len(registros_metadata)} instancias creadas.\n")


# =============================================================================
# EJECUCIÓN DIRECTA
# =============================================================================
if __name__ == "__main__":
    generar_instancias(
        cantidad=5,
        clientes=[10, 15, 25, 50, 140],
        seed_base=42,
        distribucion="mixta",
        pct_aleatorio=0.3,
        n_clusters=5,
        rango_demanda=(10, 200),
        tipo_ventanas="medianas",
        directorio_salida="instancias/",
    )