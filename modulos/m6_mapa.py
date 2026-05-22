# =============================================================================
# MÓDULO 6 — Visualización de rutas en mapa HTML
# Proyecto: Optimización Distribución Última Milla — Santiago, Chile
# =============================================================================
# Responsabilidad:
#   - Recibir un ResultadoSoft (m4_3_soft / m4_4_vns) + DataFrame geocodificado
#   - Generar un mapa HTML interactivo con folium:
#       · Depósito marcado con ícono especial (rojo/star)
#       · Cada ruta dibujada en color distinto
#       · Marcadores de clientes con popup detallado
#       · Leyenda con KPIs del resultado
#   - Guardar el HTML en la ruta indicada
#
# Dependencia externa: folium
#   pip install folium
#
# Interfaz pública:
#   generar_mapa(resultado, df_geo, deposito_coords, ruta_salida, titulo)
# =============================================================================

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

try:
    import urllib.request, json as _json
    _URLLIB_OK = True
except ImportError:
    _URLLIB_OK = False

try:
    import folium
    from folium.plugins import FloatImage
    _FOLIUM_OK = True
except ImportError:
    _FOLIUM_OK = False

logging.basicConfig(
    level=logging.INFO,
    format="[M6-Mapa] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paleta de colores para rutas (hasta 20 rutas; se recicla si hay más)
# ---------------------------------------------------------------------------
_COLORES = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffffff",
]


_OSRM_SERVIDORES = [
    "https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson",
    "https://routing.openstreetmap.de/routed-car/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson",
]
_OSRM_TIMEOUT = 15


def _osrm_segmento(origen: tuple[float, float],
                   destino: tuple[float, float]) -> list[tuple[float, float]] | None:
    """
    Pide a OSRM la geometría real por calles entre dos puntos.
    Intenta múltiples servidores. Retorna lista de (lat, lon) o None si todos fallan.
    """
    if not _URLLIB_OK:
        return None
    lat1, lon1 = origen
    lat2, lon2 = destino

    for url_tmpl in _OSRM_SERVIDORES:
        url = url_tmpl.format(lat1=lat1, lon1=lon1, lat2=lat2, lon2=lon2)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CVRPTW-Capstone/1.0"})
            with urllib.request.urlopen(req, timeout=_OSRM_TIMEOUT) as resp:
                data = _json.loads(resp.read())
            if data.get("code") != "Ok":
                logger.warning(f"OSRM respondió code={data.get('code')} — {url[:60]}")
                continue
            coords = data["routes"][0]["geometry"]["coordinates"]
            # OSRM devuelve [lon, lat]; folium necesita [lat, lon]
            return [(c[1], c[0]) for c in coords]
        except Exception as exc:
            logger.warning(f"OSRM falló en {url[:60]}: {exc}")

    logger.warning("Todos los servidores OSRM fallaron para este segmento. Usando línea recta.")
    return None


def _osrm_ping() -> bool:
    """Verifica conectividad con al menos un servidor OSRM antes de generar el mapa."""
    test_url = _OSRM_SERVIDORES[0].format(
        lon1=-70.6483, lat1=-33.4569, lon2=-70.63, lat2=-33.45)
    for url_tmpl in _OSRM_SERVIDORES:
        url = url_tmpl.format(lon1=-70.6483, lat1=-33.4569, lon2=-70.63, lat2=-33.45)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CVRPTW-Capstone/1.0"})
            with urllib.request.urlopen(req, timeout=_OSRM_TIMEOUT) as resp:
                data = _json.loads(resp.read())
            if data.get("code") == "Ok":
                logger.info(f"OSRM conectado: {url[:60]}")
                # Reusar este servidor primero en la lista
                _OSRM_SERVIDORES.insert(0, _OSRM_SERVIDORES.pop(_OSRM_SERVIDORES.index(url_tmpl)))
                return True
        except Exception as exc:
            logger.warning(f"OSRM ping falló en {url[:60]}: {exc}")
    return False


def _osrm_geometria_ruta(secuencia: list[int],
                          coords: dict,
                          deposito_coords: tuple[float, float]) -> list[tuple[float, float]]:
    """
    Construye la geometría completa de una ruta consultando OSRM segmento a segmento.
    Devuelve lista de puntos (lat, lon) para PolyLine. Si algún segmento falla,
    ese tramo se dibuja como línea recta.
    """
    puntos_nodo = []
    for nodo in secuencia:
        if nodo == 0:
            puntos_nodo.append(deposito_coords)
        elif nodo in coords:
            puntos_nodo.append(coords[nodo])

    if len(puntos_nodo) < 2:
        return puntos_nodo

    geometria: list[tuple[float, float]] = []
    for i in range(len(puntos_nodo) - 1):
        seg = _osrm_segmento(puntos_nodo[i], puntos_nodo[i + 1])
        if seg:
            # Evitar duplicar el punto de unión entre segmentos
            if geometria:
                seg = seg[1:]
            geometria.extend(seg)
        else:
            if geometria:
                geometria.append(puntos_nodo[i + 1])
            else:
                geometria.extend([puntos_nodo[i], puntos_nodo[i + 1]])
        time.sleep(0.15)   # cortesía al servidor público

    return geometria


def _min_a_hora(minutos: float) -> str:
    """Convierte minutos desde medianoche a string 'HH:MM'."""
    h = int(minutos) // 60
    m = int(minutos) % 60
    return f"{h:02d}:{m:02d}"


def _color_ruta(idx: int) -> str:
    return _COLORES[idx % len(_COLORES)]


# =============================================================================
# CONSTRUCCIÓN DE LOOKUPS A PARTIR DEL DataFrame
# =============================================================================

def _construir_lookups(df_geo: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    """
    Extrae de df_geo cuatro dicts indexados por nodo_id (int):
        coords   : {nodo_id: (lat, lon)}
        orden    : {nodo_id: numero_orden}
        peso     : {nodo_id: peso_kg}
        nombre   : {nodo_id: nombre_cliente}   (si existe la columna)
    """
    coords: dict[int, tuple[float, float]] = {}
    orden:  dict[int, str]   = {}
    peso:   dict[int, float] = {}
    nombre: dict[int, str]   = {}

    for _, row in df_geo.iterrows():
        nid = row.get("nodo_id")
        if pd.isna(nid):
            continue
        nid = int(nid)
        coords[nid] = (float(row["lat"]), float(row["lon"]))
        orden[nid]  = str(row.get("numero_orden", f"N{nid}"))
        peso[nid]   = float(row.get("peso_kg", 0.0))
        nombre[nid] = str(row.get("nombre_cliente", ""))

    return coords, orden, peso, nombre


# =============================================================================
# LEYENDA HTML
# =============================================================================

def _html_leyenda(resultado, titulo: str) -> str:
    """Genera el HTML de la leyenda flotante con KPIs del resultado."""
    params = resultado.parametros
    q_str  = f"{params.Q:.0f} kg" if params else "—"

    rutas_info = []
    for i, ruta in enumerate(resultado.rutas):
        color = _color_ruta(i)
        n_clientes = len([n for n in ruta.secuencia_nodos if n != 0])
        util_pct   = (ruta.carga_kg / params.Q * 100) if params and params.Q else 0
        rutas_info.append(
            f'<tr>'
            f'<td><span style="background:{color};border-radius:3px;'
            f'padding:2px 8px;">&nbsp;</span></td>'
            f'<td style="padding:0 6px">V{i+1}</td>'
            f'<td>{n_clientes} clientes</td>'
            f'<td>{ruta.carga_kg:.0f} kg ({util_pct:.0f}%)</td>'
            f'<td>{ruta.km_ruta:.1f} km</td>'
            f'</tr>'
        )

    filas_rutas = "\n".join(rutas_info)
    gap_str = (
        f"{resultado.gap_optimalidad_pct:.1f}%"
        if resultado.gap_optimalidad_pct > 0
        else "óptimo"
    )

    return f"""
    <div id="leyenda" style="
        position: fixed; bottom: 30px; left: 30px; z-index: 9999;
        background: rgba(255,255,255,0.93); border: 1px solid #ccc;
        border-radius: 8px; padding: 14px 18px; font-family: Arial, sans-serif;
        font-size: 13px; max-width: 420px; box-shadow: 2px 2px 6px rgba(0,0,0,0.2);
    ">
        <b style="font-size:14px">{titulo}</b>
        <hr style="margin:6px 0">
        <table style="border-collapse:collapse; width:100%">
            <tr><td><b>Estado</b></td><td colspan="4">{resultado.estado}</td></tr>
            <tr><td><b>Rutas</b></td>
                <td colspan="4">{resultado.vehiculos_usados} vehículos
                ({resultado.clientes_atendidos} clientes)</td></tr>
            <tr><td><b>Km totales</b></td>
                <td colspan="4">{resultado.km_totales:.1f} km</td></tr>
            <tr><td><b>Costo total</b></td>
                <td colspan="4">${resultado.costo_total_clp:,.0f} CLP</td></tr>
            <tr><td><b>Con atraso</b></td>
                <td colspan="4">{resultado.clientes_con_atraso} clientes</td></tr>
            <tr><td><b>Cap. vehículo</b></td>
                <td colspan="4">{q_str}</td></tr>
            <tr><td><b>Gap / MIP</b></td>
                <td colspan="4">{gap_str}</td></tr>
            <tr><td><b>T. resolución</b></td>
                <td colspan="4">{resultado.tiempo_resolucion_seg:.1f} s</td></tr>
        </table>
        <hr style="margin:6px 0">
        <b>Detalle por vehículo:</b>
        <table style="border-collapse:collapse; width:100%; margin-top:4px">
            <tr style="color:#555; font-size:11px">
                <th></th><th></th>
                <th style="text-align:left">Stops</th>
                <th style="text-align:left">Carga</th>
                <th style="text-align:left">Km</th>
            </tr>
            {filas_rutas}
        </table>
    </div>
    """


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def generar_mapa(
    resultado,
    df_geo: pd.DataFrame,
    deposito_coords: tuple[float, float],
    ruta_salida: str | Path,
    titulo: str = "Rutas CVRPTW",
    usar_osrm: bool = False,
) -> Path:
    """
    Genera un mapa HTML interactivo a partir de un ResultadoSoft.

    Parámetros
    ----------
    resultado       : ResultadoSoft de m4_3_soft o m4_4_vns
    df_geo          : DataFrame geocodificado (salida de m2 con nodo_id, lat, lon)
    deposito_coords : (lat, lon) del depósito
    ruta_salida     : ruta del archivo HTML de salida
    titulo          : título que aparece en la leyenda y la pestaña del navegador
    usar_osrm       : True → traza rutas reales por calles (requiere internet);
                      False → líneas rectas entre paradas (default)

    Retorna
    -------
    Path del archivo HTML generado

    Requisitos
    ----------
    pip install folium
    """
    if not _FOLIUM_OK:
        raise ImportError(
            "folium no está instalado. Ejecuta: pip install folium"
        )

    if usar_osrm:
        logger.info("Verificando conectividad OSRM antes de generar el mapa...")
        if not _osrm_ping():
            logger.warning(
                "⚠ No se pudo conectar con ningún servidor OSRM. "
                "El mapa se generará con líneas rectas (Haversine). "
                "Verifique su conexión a internet."
            )
            usar_osrm = False

    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Lookups de coordenadas y atributos
    # ------------------------------------------------------------------
    coords, orden, peso, nombre = _construir_lookups(df_geo)

    # Centro del mapa: promedio de todos los nodos cliente
    if coords:
        lat_c = sum(v[0] for v in coords.values()) / len(coords)
        lon_c = sum(v[1] for v in coords.values()) / len(coords)
    else:
        lat_c, lon_c = deposito_coords

    # ------------------------------------------------------------------
    # 2. Mapa base
    # ------------------------------------------------------------------
    mapa = folium.Map(
        location=[lat_c, lon_c],
        zoom_start=12,
        tiles="CartoDB positron",
    )

    # Título en barra superior
    titulo_html = f"""
    <div style="position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
         z-index: 9999; background: rgba(255,255,255,0.9); padding: 6px 18px;
         border-radius: 6px; border: 1px solid #aaa; font-family: Arial;
         font-size: 15px; font-weight: bold; pointer-events: none;">
        {titulo}
    </div>"""
    mapa.get_root().html.add_child(folium.Element(titulo_html))

    # ------------------------------------------------------------------
    # 3. Marcador del depósito
    # ------------------------------------------------------------------
    folium.Marker(
        location=list(deposito_coords),
        tooltip="Depósito",
        popup=folium.Popup(
            f"<b>DEPÓSITO</b><br>Lat: {deposito_coords[0]:.5f}<br>"
            f"Lon: {deposito_coords[1]:.5f}",
            max_width=200,
        ),
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(mapa)

    # ------------------------------------------------------------------
    # 4. Rutas y clientes
    # ------------------------------------------------------------------
    for i, ruta in enumerate(resultado.rutas):
        color    = _color_ruta(i)
        secuencia = ruta.secuencia_nodos  # [0, n1, n2, ..., 0]

        # ---- Líneas de la ruta ----
        if usar_osrm:
            logger.info(f"OSRM: obteniendo geometría de ruta V{i+1} ({len([n for n in secuencia if n!=0])} clientes)...")
            puntos_linea = _osrm_geometria_ruta(secuencia, coords, deposito_coords)
        else:
            puntos_linea = []
            for nodo in secuencia:
                if nodo == 0:
                    puntos_linea.append(deposito_coords)
                elif nodo in coords:
                    puntos_linea.append(coords[nodo])

        if len(puntos_linea) >= 2:
            folium.PolyLine(
                locations=puntos_linea,
                color=color,
                weight=3,
                opacity=0.8,
                tooltip=f"Vehículo {i+1} — {ruta.km_ruta:.1f} km",
            ).add_to(mapa)

        # ---- Marcadores de clientes ----
        clientes_seq = [n for n in secuencia if n != 0]
        for parada, nodo in enumerate(clientes_seq, start=1):
            if nodo not in coords:
                logger.warning(f"nodo_id {nodo} no encontrado en df_geo, se omite.")
                continue

            lat, lon = coords[nodo]
            num_orden  = orden.get(nodo, f"N{nodo}")
            peso_kg    = peso.get(nodo, 0.0)
            nom        = nombre.get(nodo, "")

            # Hora estimada de llegada
            hora_str = "--:--"
            atraso_min_val = 0.0
            if hasattr(ruta, "inicio_servicio") and ruta.inicio_servicio:
                mins = ruta.inicio_servicio.get(nodo)
                if mins is not None:
                    hora_str = _min_a_hora(mins)
            if hasattr(ruta, "atraso_min") and ruta.atraso_min:
                atraso_min_val = ruta.atraso_min.get(nodo, 0.0)

            atraso_str = (
                f'<span style="color:red">⚠ {atraso_min_val:.0f} min de atraso</span>'
                if atraso_min_val > 0
                else '<span style="color:green">✓ en ventana</span>'
            )

            # Número de parada dentro del círculo
            icon = folium.DivIcon(
                html=(
                    f'<div style="'
                    f'background:{color}; color:white; border-radius:50%;'
                    f'width:22px; height:22px; display:flex; align-items:center;'
                    f'justify-content:center; font-size:11px; font-weight:bold;'
                    f'border:2px solid white; box-shadow:1px 1px 3px rgba(0,0,0,.4);">'
                    f'{parada}</div>'
                ),
                icon_size=(22, 22),
                icon_anchor=(11, 11),
            )

            popup_html = (
                f"<b>{num_orden}</b><br>"
                f"Cliente: {nom}<br>"
                f"Peso: {peso_kg:.1f} kg<br>"
                f"Llegada est.: {hora_str}<br>"
                f"{atraso_str}<br>"
                f"Vehículo: {i+1} | Parada: {parada}"
            )

            folium.Marker(
                location=[lat, lon],
                tooltip=f"V{i+1}-P{parada} | {num_orden}",
                popup=folium.Popup(popup_html, max_width=220),
                icon=icon,
            ).add_to(mapa)

    # ------------------------------------------------------------------
    # 5. Leyenda con KPIs
    # ------------------------------------------------------------------
    leyenda_html = _html_leyenda(resultado, titulo)
    mapa.get_root().html.add_child(folium.Element(leyenda_html))

    # ------------------------------------------------------------------
    # 6. Guardar HTML
    # ------------------------------------------------------------------
    mapa.save(str(ruta_salida))
    logger.info(f"Mapa guardado: {ruta_salida}")
    return ruta_salida


# =============================================================================
# EJECUCIÓN DIRECTA (demo)
# =============================================================================

if __name__ == "__main__":
    print("m6_mapa.py — módulo de visualización de rutas")
    print("Uso: from modulos.m6_mapa import generar_mapa")
    print("     generar_mapa(resultado, df_geo, deposito_coords, 'mapa.html')")
