# =============================================================================
# MÓDULO 2 — Visualización geográfica (complemento de m2_geo.py)
# Genera un mapa HTML interactivo con los nodos del día en Santiago
# =============================================================================
# Uso:
#   python modulos/m2_geo_map.py 2026-12-02
#   python modulos/m2_geo_map.py 2026-12-02 osrm   ← para ver rutas reales
#
# Salida:
#   datos_ultima_milla/mapa_<fecha>.html  (abrir en cualquier navegador)
# =============================================================================

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import folium
from folium.plugins import AntPath
from modulos.m1_ingesta import cargar_ordenes_del_dia
from modulos.m2_geo import (
    geocodificar_ordenes,
    _construir_matrices_haversine,
    _construir_matrices_osrm,
    DEPOSITO_DEFAULT,
)

# ---------------------------------------------------------------------------
# Constantes visuales
# ---------------------------------------------------------------------------
COLOR_DEPOSITO = "#e74c3c"   # rojo
COLOR_CLIENTE  = "#2980b9"   # azul
COLOR_RUTA_H   = "#95a5a6"   # gris  (Haversine — línea recta)
COLOR_RUTA_O   = "#27ae60"   # verde (OSRM — ruta real)

SALIDA = Path(__file__).resolve().parent.parent / "datos_ultima_milla"


# =============================================================================
# RUTAS REALES DESDE OSRM (paso a paso por calles)
# =============================================================================

def _ruta_osrm(origen: tuple, destino: tuple) -> list[tuple]:
    """
    Pide a OSRM la geometría completa de la ruta entre dos puntos.
    Retorna lista de (lat, lon) que traza el camino por calles.
    """
    import requests
    lon1, lat1 = origen[1], origen[0]
    lon2, lat2 = destino[1], destino[0]
    url = (
        f"http://router.project-osrm.org/route/v1/driving/"
        f"{lon1},{lat1};{lon2},{lat2}"
        f"?overview=full&geometries=geojson"
    )
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        coords = r.json()["routes"][0]["geometry"]["coordinates"]
        return [(lat, lon) for lon, lat in coords]
    except Exception:
        return [origen, destino]


# =============================================================================
# CONSTRUCCIÓN DEL MAPA
# =============================================================================

def generar_mapa(
    fecha: str,
    metodo: str = "haversine",
    mostrar_rutas_deposito: bool = True,
) -> Path:
    """
    Genera un mapa HTML interactivo para las órdenes de una fecha.

    Parámetros
    ----------
    fecha                  : 'YYYY-MM-DD'
    metodo                 : 'haversine' o 'osrm'
    mostrar_rutas_deposito : dibuja línea depósito → cada cliente

    Retorna
    -------
    Ruta del archivo HTML generado
    """

    # 1. Cargar y geocodificar órdenes
    print(f"\nCargando ordenes del {fecha}...")
    df_ordenes = cargar_ordenes_del_dia(fecha)
    if df_ordenes.empty:
        print(f"Sin ordenes para {fecha}.")
        sys.exit(0)

    print(f"Geocodificando {len(df_ordenes)} ordenes...")
    df_geo = geocodificar_ordenes(df_ordenes)
    df_geo = df_geo[df_geo["lat"].notna()].reset_index(drop=True)

    nodos = [DEPOSITO_DEFAULT] + list(zip(df_geo["lat"], df_geo["lon"]))
    n_clientes = len(nodos) - 1

    # 2. Calcular matrices de distancia
    print(f"Calculando distancias ({metodo})...")
    if metodo == "osrm":
        dist, tiempo = _construir_matrices_osrm(nodos)
    else:
        dist, tiempo = _construir_matrices_haversine(nodos)

    # 3. Crear mapa centrado en Santiago
    centro = (-33.46, -70.65)
    mapa = folium.Map(
        location=centro,
        zoom_start=12,
        tiles="CartoDB positron",
    )

    # 4. Capa: líneas depósito → clientes
    if mostrar_rutas_deposito:
        capa_rutas = folium.FeatureGroup(name="Distancias deposito-cliente", show=True)

        for j in range(1, len(nodos)):
            if metodo == "osrm":
                puntos = _ruta_osrm(nodos[0], nodos[j])
                color  = COLOR_RUTA_O
                peso   = 2.5
            else:
                puntos = [nodos[0], nodos[j]]
                color  = COLOR_RUTA_H
                peso   = 1.5

            km  = dist[0, j]
            min_= tiempo[0, j]
            orden = df_geo.at[j - 1, "numero_orden"]

            folium.PolyLine(
                locations=puntos,
                color=color,
                weight=peso,
                opacity=0.6,
                tooltip=f"{orden} — {km:.1f} km | {min_:.0f} min",
            ).add_to(capa_rutas)

        capa_rutas.add_to(mapa)

    # 5. Capa: marcadores de clientes
    capa_clientes = folium.FeatureGroup(name="Clientes", show=True)

    for j, row in df_geo.iterrows():
        km_dep  = dist[0, j + 1]
        min_dep = tiempo[0, j + 1]

        popup_html = f"""
        <div style='font-family:sans-serif; font-size:13px; min-width:200px'>
            <b>{row['numero_orden']}</b><br>
            <hr style='margin:4px 0'>
            <b>Cliente:</b> {row.get('nombre_cliente', '—')}<br>
            <b>Direccion:</b> {row['direccion']}<br>
            <b>Peso:</b> {row.get('peso_kg', '—')} kg<br>
            <hr style='margin:4px 0'>
            <b>Dist. deposito:</b> {km_dep:.2f} km<br>
            <b>Tiempo:</b> {min_dep:.0f} min<br>
            <b>Coords:</b> ({row['lat']:.5f}, {row['lon']:.5f})
        </div>
        """

        folium.CircleMarker(
            location=(row["lat"], row["lon"]),
            radius=8,
            color="white",
            weight=2,
            fill=True,
            fill_color=COLOR_CLIENTE,
            fill_opacity=0.9,
            tooltip=f"C{j+1} — {row['numero_orden']}",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(capa_clientes)

        # Etiqueta con número de cliente
        folium.Marker(
            location=(row["lat"], row["lon"]),
            icon=folium.DivIcon(
                html=f'<div style="font-size:9px;font-weight:bold;color:white;'
                     f'background:{COLOR_CLIENTE};border-radius:50%;'
                     f'width:18px;height:18px;line-height:18px;'
                     f'text-align:center;margin-top:-9px;margin-left:-9px">'
                     f'C{j+1}</div>',
                icon_size=(18, 18),
                icon_anchor=(9, 9),
            ),
        ).add_to(capa_clientes)

    capa_clientes.add_to(mapa)

    # 6. Marcador del depósito
    capa_deposito = folium.FeatureGroup(name="Deposito", show=True)
    dep_popup = f"""
    <div style='font-family:sans-serif;font-size:13px'>
        <b>DEPOSITO</b><br>
        Estacion Central, Santiago<br>
        <b>Coords:</b> {DEPOSITO_DEFAULT[0]}, {DEPOSITO_DEFAULT[1]}<br>
        <b>Clientes del dia:</b> {n_clientes}
    </div>
    """
    folium.Marker(
        location=DEPOSITO_DEFAULT,
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
        tooltip="Deposito",
        popup=folium.Popup(dep_popup, max_width=220),
    ).add_to(capa_deposito)
    capa_deposito.add_to(mapa)

    # 7. Panel de resumen (esquina superior derecha)
    km_vals  = [dist[0, j] for j in range(1, len(nodos))]
    min_vals = [tiempo[0, j] for j in range(1, len(nodos))]
    resumen_html = f"""
    <div style="
        position: fixed; top: 10px; right: 10px; z-index: 1000;
        background: white; padding: 12px 16px; border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        font-family: sans-serif; font-size: 13px; min-width: 180px;
    ">
        <b style="font-size:14px">Resumen del dia</b><br>
        <hr style="margin:6px 0">
        <b>Fecha:</b> {fecha}<br>
        <b>Metodo:</b> {metodo.upper()}<br>
        <b>Clientes:</b> {n_clientes}<br>
        <b>Peso total:</b> {df_geo['peso_kg'].sum():.1f} kg<br>
        <hr style="margin:6px 0">
        <b>Dist. max deposito:</b> {max(km_vals):.1f} km<br>
        <b>Dist. min deposito:</b> {min(km_vals):.1f} km<br>
        <b>Dist. media:</b> {sum(km_vals)/len(km_vals):.1f} km<br>
        <b>Tiempo max:</b> {max(min_vals):.0f} min
    </div>
    """
    mapa.get_root().html.add_child(folium.Element(resumen_html))

    # 8. Control de capas + escala
    folium.LayerControl(collapsed=False).add_to(mapa)
    folium.plugins.MeasureControl(position="bottomleft").add_to(mapa)

    # 9. Guardar
    SALIDA.mkdir(exist_ok=True)
    ruta_html = SALIDA / f"mapa_{fecha}_{metodo}.html"
    mapa.save(str(ruta_html))

    print(f"\nMapa guardado en: {ruta_html}")
    print(f"  Clientes mapeados : {n_clientes}")
    print(f"  Metodo distancia  : {metodo}")
    print(f"  Abre el archivo .html en tu navegador para verlo\n")

    return ruta_html


# =============================================================================
# EJECUCIÓN DIRECTA
# =============================================================================

if __name__ == "__main__":
    fecha  = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    metodo = sys.argv[2] if len(sys.argv) > 2 else "haversine"
    generar_mapa(fecha, metodo)
