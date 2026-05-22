# =============================================================================
# MÓDULO 2 — Procesamiento geográfico
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Responsabilidad:
#   - Geocodificar direcciones → (lat, lon) usando Photon/OSM (sin API key)
#   - Persistir cache de geocodificación para no re-consultar
#   - Construir matriz de distancias y tiempos entre depósito y clientes
#   - Método rápido: Haversine (offline)
#   - Método real:   OSRM (rutas reales por calles, sin costo)
# =============================================================================

import re
import math
import time
import logging
import requests
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[M2-Geo] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
# Coordenadas del depósito por defecto (Estación Central, Santiago)
DEPOSITO_DEFAULT = (-33.4569, -70.6483)

# Cache de geocodificación
_BASE = Path(__file__).resolve().parent.parent / "datos_ultima_milla"
CACHE_GEO = _BASE / "cache_geocodificacion.csv"

# Velocidad promedio urbana Santiago (km/h) — para Haversine
VELOCIDAD_KMH = 28.0

# URL servidor OSRM público (sin costo, requiere internet)
OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving/{coords}?annotations=distance,duration"

# Límite de coordenadas por request OSRM (servidor público)
OSRM_MAX_COORDS = 100


# =============================================================================
# CACHÉ DE GEOCODIFICACIÓN
# =============================================================================

def _cargar_cache(ruta: Path = CACHE_GEO) -> dict[str, tuple[float, float]]:
    """
    Carga el cache CSV → dict {direccion_limpia: (lat, lon)}.
    Retorna dict vacío si el archivo no existe.
    """
    if not ruta.exists():
        return {}
    try:
        df = pd.read_csv(ruta, dtype=str)
        cache = {}
        for _, row in df.iterrows():
            try:
                cache[row["direccion"]] = (float(row["lat"]), float(row["lon"]))
            except (ValueError, KeyError):
                pass
        logger.info(f"Cache cargado: {len(cache)} direcciones.")
        return cache
    except Exception as e:
        logger.warning(f"No se pudo leer el cache ({e}). Se usará cache vacío.")
        return {}


def _guardar_cache(cache: dict[str, tuple[float, float]], ruta: Path = CACHE_GEO) -> None:
    """Persiste el cache a CSV."""
    rows = [{"direccion": k, "lat": v[0], "lon": v[1]} for k, v in cache.items()]
    pd.DataFrame(rows).to_csv(ruta, index=False, encoding="utf-8")
    logger.info(f"Cache guardado: {len(rows)} entradas en {ruta.name}")


# =============================================================================
# PREPROCESADO DE DIRECCIÓN PARA GEOCODIFICACIÓN
# =============================================================================

def _preparar_direccion(direccion: str) -> str:
    """
    Limpia la dirección para mejorar tasa de éxito en Photon/OSM:
    - Elimina número de depto/oficina
    - Normaliza abreviaturas ('Stgo' → 'Santiago')
    - Asegura que termine en ', Chile'
    """
    d = direccion

    # Quitar depto / dpto / oficina con número
    d = re.sub(r'\b[Dd][Ee][Pp][Tt]?[Oo]\.?\s*\d+\b', '', d)
    d = re.sub(r'\b[Oo][Ff]\.?\s*\d+\b', '', d)

    # Normalizar abreviaturas
    d = re.sub(r'\bStgo\.?\b', 'Santiago', d, flags=re.IGNORECASE)
    d = re.sub(r'\bSantiago\s+De\s+Chile\b', 'Santiago, Chile', d, flags=re.IGNORECASE)

    # Limpiar puntuación sobrante
    d = re.sub(r',\s*,', ',', d)
    d = re.sub(r'\s+', ' ', d).strip().strip(',').strip()

    # Asegurar que termine con Chile
    if not re.search(r'chile', d, re.IGNORECASE):
        d = d + ', Chile'

    return d


# =============================================================================
# GEOCODIFICACIÓN CON PHOTON (OSM)
# =============================================================================

_HEADERS = {"User-Agent": "cvrp-capstone-ultima-milla/1.0 (contacto@capstone.cl)"}

# Prefijos de tipo de calle que Photon maneja mejor sin ellos
_PREFIJOS_CALLE = re.compile(
    r"^(Calle|Pasaje|Psje\.?|Av\.|Avenida|Pje\.?)\s+",
    re.IGNORECASE,
)


def _variantes_geocodificacion(direccion_limpia: str) -> list[str]:
    """
    Genera hasta 4 variantes de una dirección para intentar con Photon.
    Orden de especificidad: más específica → más genérica.
    """
    variantes = [direccion_limpia]

    # Variante 2: quitar prefijo de tipo de calle ("Calle ", "Av. ", etc.)
    sin_prefijo = _PREFIJOS_CALLE.sub("", direccion_limpia).strip()
    if sin_prefijo != direccion_limpia:
        variantes.append(sin_prefijo)

    # Variante 3: reemplazar la comuna por "Santiago" al final
    # Útil cuando la comuna no está bien indexada en OSM pero la calle sí
    v3 = re.sub(
        r",\s*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?: [A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)*,\s*Chile$",
        ", Santiago, Chile",
        sin_prefijo,
    )
    if v3 not in variantes:
        variantes.append(v3)

    # Variante 4: solo número de calle + nombre de calle + "Santiago, Chile"
    # Extrae el primer token numérico como número, el anterior como nombre de calle
    match = re.match(r"^(.+?)\s+(\d+)", sin_prefijo)
    if match:
        v4 = f"{match.group(1)} {match.group(2)}, Santiago, Chile"
        if v4 not in variantes:
            variantes.append(v4)

    return variantes


def _geocodificar_photon(direccion: str, timeout: int = 10) -> tuple[float, float] | None:
    """
    Llama a la API de Photon (geocodificador OSM, gratuito, sin API key).
    Retorna (lat, lon) o None si no encuentra resultado.
    """
    url = "https://photon.komoot.io/api/"
    params = {"q": direccion, "limit": 1}
    try:
        r = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
        r.raise_for_status()
        features = r.json().get("features", [])
        if features:
            lon, lat = features[0]["geometry"]["coordinates"]
            return (lat, lon)
    except Exception as e:
        logger.debug(f"Photon error para '{direccion[:40]}': {e}")
    return None


def geocodificar_ordenes(
    df_ordenes: pd.DataFrame,
    col_direccion: str = "direccion",
    cache_path: Path = CACHE_GEO,
    delay_segundos: float = 1.1,
) -> pd.DataFrame:
    """
    Agrega columnas 'lat' y 'lon' al DataFrame de órdenes.
    Usa cache para no repetir llamadas ya realizadas.
    Las órdenes que no puedan geocodificarse quedan con NaN y se registra una advertencia.

    Parámetros
    ----------
    df_ordenes       : DataFrame proveniente de m1_ingesta
    col_direccion    : nombre de la columna con la dirección
    cache_path       : ruta del archivo CSV de cache
    delay_segundos   : tiempo entre llamadas a la API (respetar límite de cortesía)

    Retorna
    -------
    DataFrame con columnas adicionales: lat, lon, geocodificado (bool)
    """
    cache = _cargar_cache(cache_path)
    df = df_ordenes.copy()
    df["lat"] = float("nan")
    df["lon"] = float("nan")
    df["geocodificado"] = False

    nuevas_en_cache = 0
    fallos = []

    for idx, row in df.iterrows():
        dir_original = str(row[col_direccion])
        dir_limpia = _preparar_direccion(dir_original)

        # Buscar en cache primero
        if dir_limpia in cache:
            lat, lon = cache[dir_limpia]
            df.at[idx, "lat"] = lat
            df.at[idx, "lon"] = lon
            df.at[idx, "geocodificado"] = True
            continue

        # Intentar cada variante hasta obtener resultado
        resultado = None
        for variante in _variantes_geocodificacion(dir_limpia):
            resultado = _geocodificar_photon(variante)
            time.sleep(delay_segundos)
            if resultado:
                break

        if resultado:
            lat, lon = resultado
            cache[dir_limpia] = (lat, lon)
            df.at[idx, "lat"] = lat
            df.at[idx, "lon"] = lon
            df.at[idx, "geocodificado"] = True
            nuevas_en_cache += 1
        else:
            fallos.append(row.get("numero_orden", idx))
            logger.warning(f"No se pudo geocodificar: {dir_original[:60]}")

    # Persistir cache si hubo nuevas entradas
    if nuevas_en_cache > 0:
        _guardar_cache(cache, cache_path)

    geocodificadas = df["geocodificado"].sum()
    logger.info(
        f"Geocodificacion completa: {geocodificadas}/{len(df)} exitosas "
        f"| {len(fallos)} fallos | {nuevas_en_cache} nuevas en cache"
    )

    if fallos:
        logger.warning(f"Ordenes sin coordenadas: {fallos}")

    return df


# =============================================================================
# DISTANCIAS — HAVERSINE (offline, rápido)
# =============================================================================

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia en km entre dos puntos geográficos (fórmula Haversine)."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def _construir_matrices_haversine(
    nodos: list[tuple[float, float]],
    velocidad_kmh: float = VELOCIDAD_KMH,
) -> tuple[dict, dict]:
    """
    Construye matrices distancia y tiempo usando Haversine.
    nodos[0] = depósito, nodos[1..n] = clientes.

    Retorna
    -------
    dist  : dict {(i,j): km}
    tiempo: dict {(i,j): minutos}
    """
    n = len(nodos)
    dist   = {}
    tiempo = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                dist[i, j] = 0.0
                tiempo[i, j] = 0.0
            else:
                km = _haversine_km(*nodos[i], *nodos[j])
                dist[i, j] = km
                tiempo[i, j] = (km / velocidad_kmh) * 60  # minutos
    return dist, tiempo


# =============================================================================
# DISTANCIAS — OSRM (rutas reales por calles)
# =============================================================================

def _osrm_chunk(
    nodos: list[tuple[float, float]],
    sources: list[int],
    destinations: list[int],
) -> tuple[list[list[float]], list[list[float]]]:
    """
    Llama a la API OSRM table para un subconjunto de nodos.
    Retorna (distancias_m, duraciones_s) como matrices.
    """
    coord_str = ";".join(f"{lon},{lat}" for lat, lon in nodos)
    sources_str = ";".join(str(i) for i in sources)
    dest_str    = ";".join(str(i) for i in destinations)

    url = (
        f"http://router.project-osrm.org/table/v1/driving/{coord_str}"
        f"?sources={sources_str}&destinations={dest_str}&annotations=distance,duration"
    )
    r = requests.get(url, headers=_HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()

    if data.get("code") != "Ok":
        raise RuntimeError(f"OSRM error: {data.get('message', 'desconocido')}")

    return data["distances"], data["durations"]


def _construir_matrices_osrm(
    nodos: list[tuple[float, float]],
) -> tuple[dict, dict]:
    """
    Construye matrices distancia (km) y tiempo (min) usando OSRM.
    Divide en chunks si hay más de OSRM_MAX_COORDS nodos.

    nodos[0] = depósito, nodos[1..n] = clientes.
    """
    n = len(nodos)
    dist   = {(i, j): 0.0 for i in range(n) for j in range(n)}
    tiempo = {(i, j): 0.0 for i in range(n) for j in range(n)}

    # Si cabe en un solo request
    if n <= OSRM_MAX_COORDS:
        logger.info(f"OSRM: solicitando matriz {n}x{n} en un request...")
        dists_m, durs_s = _osrm_chunk(nodos, list(range(n)), list(range(n)))
        for i in range(n):
            for j in range(n):
                dist[i, j]   = (dists_m[i][j] or 0.0) / 1000
                tiempo[i, j] = (durs_s[i][j]  or 0.0) / 60
        return dist, tiempo

    # Chunks: dividir sources en bloques de OSRM_MAX_COORDS // 2
    logger.info(f"OSRM: {n} nodos > {OSRM_MAX_COORDS}. Dividiendo en chunks...")
    chunk_size = OSRM_MAX_COORDS // 2
    todos = list(range(n))

    for src_start in range(0, n, chunk_size):
        sources = todos[src_start: src_start + chunk_size]
        for dst_start in range(0, n, chunk_size):
            destinations = todos[dst_start: dst_start + chunk_size]

            # OSRM recibe todos los nodos pero filtra por sources/destinations
            dists_m, durs_s = _osrm_chunk(nodos, sources, destinations)
            time.sleep(0.5)  # cortesía al servidor público

            for ri, i in enumerate(sources):
                for ci, j in enumerate(destinations):
                    dist[i, j]   = (dists_m[ri][ci] or 0.0) / 1000
                    tiempo[i, j] = (durs_s[ri][ci]  or 0.0) / 60

    return dist, tiempo


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def procesar_geografico(
    df_ordenes: pd.DataFrame,
    coordenadas_deposito: tuple[float, float] = DEPOSITO_DEFAULT,
    metodo_distancia: str = "haversine",
    velocidad_kmh: float = VELOCIDAD_KMH,
    geocodificar: bool = True,
    cache_path: Path = CACHE_GEO,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    Orquesta geocodificación + construcción de matrices.

    Parámetros
    ----------
    df_ordenes            : DataFrame de m1_ingesta
    coordenadas_deposito  : (lat, lon) del depósito
    metodo_distancia      : 'haversine' (offline) o 'osrm' (rutas reales)
    velocidad_kmh         : solo para Haversine
    geocodificar          : False si el df ya trae lat/lon
    cache_path            : ruta del CSV de cache

    Retorna
    -------
    df          : DataFrame con lat, lon, geocodificado
    dist        : dict {(i,j): km}   — índice 0 = depósito
    tiempo      : dict {(i,j): min}  — índice 0 = depósito
    """
    # 1. Geocodificar
    if geocodificar:
        logger.info("Iniciando geocodificacion de direcciones...")
        df = geocodificar_ordenes(df_ordenes, cache_path=cache_path)
    else:
        df = df_ordenes.copy()

    # 2. Filtrar órdenes sin coordenadas
    sin_coords = df[df["lat"].isna() | df["lon"].isna()]
    if not sin_coords.empty:
        logger.warning(
            f"Se excluyen {len(sin_coords)} ordenes sin coordenadas del calculo de distancias."
        )
        df = df[df["lat"].notna() & df["lon"].notna()].copy()

    if df.empty:
        raise ValueError("No hay ordenes geocodificadas. No se puede construir matriz de distancias.")

    # 3. Construir lista de nodos: depósito (índice 0) + clientes
    nodos = [coordenadas_deposito] + list(zip(df["lat"], df["lon"]))
    df = df.reset_index(drop=True)
    df["nodo_id"] = range(1, len(df) + 1)  # 1-indexed (0 = depósito)

    logger.info(
        f"Construyendo matrices de distancia ({metodo_distancia}) "
        f"para {len(nodos)} nodos ({len(nodos)-1} clientes + deposito)..."
    )

    # 4. Calcular matrices
    if metodo_distancia == "osrm":
        try:
            dist, tiempo = _construir_matrices_osrm(nodos)
        except Exception as e:
            logger.warning(f"OSRM fallo ({e}). Usando Haversine como respaldo.")
            dist, tiempo = _construir_matrices_haversine(nodos, velocidad_kmh)
    else:
        dist, tiempo = _construir_matrices_haversine(nodos, velocidad_kmh)

    # 5. Estadísticas rápidas
    km_deposito_clientes = [dist[0, j] for j in range(1, len(nodos))]
    logger.info(
        f"Matrices listas — dist deposito-cliente: "
        f"min={min(km_deposito_clientes):.1f} km, "
        f"max={max(km_deposito_clientes):.1f} km, "
        f"media={sum(km_deposito_clientes)/len(km_deposito_clientes):.1f} km"
    )

    return df, dist, tiempo


# =============================================================================
# UTILIDADES DE SALIDA
# =============================================================================

def matriz_a_dataframe(
    dist: dict,
    df_ordenes: pd.DataFrame,
    deposito_nombre: str = "Deposito",
) -> pd.DataFrame:
    """
    Convierte el dict de distancias en un DataFrame etiquetado (útil para inspección).
    Filas y columnas: depósito + órdenes.
    """
    n = int(max(j for _, j in dist.keys())) + 1
    labels = [deposito_nombre] + list(df_ordenes.get("numero_orden", range(1, n)))
    matrix = [[dist.get((i, j), 0.0) for j in range(n)] for i in range(n)]
    return pd.DataFrame(matrix, index=labels[:n], columns=labels[:n])


# =============================================================================
# EJECUCIÓN DIRECTA (demo)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from modulos.m1_ingesta import cargar_ordenes_del_dia

    fecha  = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    metodo = sys.argv[2] if len(sys.argv) > 2 else "haversine"

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  MODULO 2 - Procesamiento geografico")
    print(f"  Fecha: {fecha}  |  Metodo: {metodo}")
    print(f"{sep}\n")

    # Cargar ordenes del dia
    df_ordenes = cargar_ordenes_del_dia(fecha)
    if df_ordenes.empty:
        print("Sin ordenes para esta fecha.")
        sys.exit(0)

    # Procesar
    df_geo, dist, tiempo = procesar_geografico(
        df_ordenes,
        metodo_distancia=metodo,
    )

    # Mostrar resultado
    print(f"\nCoordenadas asignadas (primeras 5):\n")
    cols_mostrar = ["numero_orden", "direccion", "lat", "lon", "geocodificado"]
    print(df_geo[cols_mostrar].head(5).to_string(index=False))

    n = len(df_geo)
    print(f"\n{'-'*60}")
    print(f"  Ordenes geocodificadas : {df_geo['geocodificado'].sum()} / {len(df_ordenes)}")
    print(f"  Nodos en matriz        : {n+1} (deposito + {n} clientes)")
    print(f"  Distancia max          : {max(dist[0,j] for j in range(1,n+1)):.2f} km")
    print(f"  Distancia min          : {min(dist[0,j] for j in range(1,n+1)):.2f} km")
    print(f"  Tiempo max deposito    : {max(tiempo[0,j] for j in range(1,n+1)):.1f} min")
    print(f"{sep}\n")
