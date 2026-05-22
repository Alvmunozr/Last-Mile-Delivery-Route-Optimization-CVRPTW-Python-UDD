#!/usr/bin/env python3
"""
GUI.py — Interfaz gráfica del Sistema de Optimización de Rutas CVRPTW
Ejecutar: python GUI.py
"""

import sys
import os
import threading
import webbrowser
import logging
import traceback
from datetime import datetime, date
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont

# ---------------------------------------------------------------------------
# Paths del proyecto
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instancias_de_prueba"))

# ---------------------------------------------------------------------------
# Imports diferidos (se importan en los hilos para no bloquear el arranque)
# ---------------------------------------------------------------------------
import pandas as pd

# ---------------------------------------------------------------------------
# Colores corporativos
# ---------------------------------------------------------------------------
C_AZUL     = "#1A3A5C"
C_AZUL_MED = "#2E6DA4"
C_AZUL_CLR = "#4A90D9"
C_BLANCO   = "#FFFFFF"
C_GRIS_CLR = "#F4F6F8"
C_GRIS_MED = "#DDE3EA"
C_GRIS_OBS = "#8A97A8"
C_VERDE    = "#27AE60"
C_ROJO     = "#E74C3C"
C_NARANJA  = "#E67E22"
C_TEXTO    = "#1C2833"


# ---------------------------------------------------------------------------
# Tooltip — muestra texto de ayuda al pasar el mouse sobre un widget
# ---------------------------------------------------------------------------
class _Tooltip:
    """Pequeña ventana emergente con texto de ayuda (estilo tooltip)."""
    def __init__(self, widget, text: str, delay: int = 500):
        self._widget  = widget
        self._text    = text
        self._delay   = delay
        self._id      = None
        self._top     = None
        widget.bind("<Enter>",    self._schedule)
        widget.bind("<Leave>",    self._cancel)
        widget.bind("<Button>",   self._cancel)

    def _schedule(self, _=None):
        self._cancel()
        self._id = self._widget.after(self._delay, self._show)

    def _cancel(self, _=None):
        if self._id:
            self._widget.after_cancel(self._id)
            self._id = None
        if self._top:
            self._top.destroy()
            self._top = None

    def _show(self):
        if self._top:
            return
        x = self._widget.winfo_rootx() + 20
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 4
        self._top = tw = tk.Toplevel(self._widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.wm_attributes("-topmost", True)
        tk.Label(tw, text=self._text,
                 justify="left", background="#FFFBE6",
                 foreground="#333333",
                 relief="solid", borderwidth=1,
                 font=("Segoe UI", 9),
                 wraplength=260,
                 padx=6, pady=4).pack()


# ---------------------------------------------------------------------------
# Logger que escribe tanto a consola como al widget de la GUI
# ---------------------------------------------------------------------------
_gui_log_widget = None

class _GUIHandler(logging.Handler):
    def emit(self, record):
        if _gui_log_widget is None:
            return
        try:
            msg = self.format(record)
            _gui_log_widget.configure(state="normal")
            _gui_log_widget.insert("end", msg + "\n")
            _gui_log_widget.see("end")
            _gui_log_widget.configure(state="disabled")
        except Exception:
            pass

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
_gui_handler = _GUIHandler()
_gui_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
logging.getLogger().addHandler(_gui_handler)
_gui_logger = logging.getLogger("GUI")
_gui_logger.setLevel(logging.DEBUG)


# =============================================================================
# UTILIDADES
# =============================================================================

def _fmt_clp(v):
    try:
        return f"${v:,.0f}"
    except Exception:
        return str(v)

def _fmt_pct(v):
    try:
        return f"{v:.1f}%"
    except Exception:
        return str(v)

def _ahora_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _run_in_thread(fn, *args, **kwargs):
    t = threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True)
    t.start()
    return t

REPORTES_DIR = ROOT / "reportes"
MAPAS_DIR    = ROOT / "mapas"


# =============================================================================
# VENTANA PRINCIPAL
# =============================================================================

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Optimización de Rutas — CVRPTW")
        self.geometry("1200x800")
        self.minsize(900, 650)
        self.configure(bg=C_GRIS_CLR)

        self._resultado_exacto = None
        self._resultado_vns    = None
        self._df_geo           = None
        self._mapa_exacto_path = None
        self._mapa_vns_path    = None
        self._sens_df          = None

        self._build_styles()
        self._build_header()
        self._build_notebook()
        self._build_log_bar()
        self._show_bienvenida()

    # ------------------------------------------------------------------
    # Estilos ttk
    # ------------------------------------------------------------------
    def _build_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")

        s.configure("TNotebook",           background=C_GRIS_CLR, borderwidth=0)
        s.configure("TNotebook.Tab",       background=C_AZUL,  foreground=C_BLANCO,
                    padding=[14, 6], font=("Segoe UI", 10, "bold"))
        s.map("TNotebook.Tab",
              background=[("selected", C_AZUL_MED)],
              foreground=[("selected", C_BLANCO)])

        s.configure("TFrame",       background=C_GRIS_CLR)
        s.configure("TLabel",       background=C_GRIS_CLR, foreground=C_TEXTO,
                    font=("Segoe UI", 10))
        s.configure("TLabelframe",  background=C_GRIS_CLR, foreground=C_AZUL,
                    font=("Segoe UI", 10, "bold"))
        s.configure("TLabelframe.Label", background=C_GRIS_CLR, foreground=C_AZUL,
                    font=("Segoe UI", 10, "bold"))
        s.configure("TEntry",       fieldbackground=C_BLANCO, foreground=C_TEXTO,
                    font=("Segoe UI", 10))
        s.configure("TCombobox",    fieldbackground=C_BLANCO, foreground=C_TEXTO,
                    font=("Segoe UI", 10))
        s.configure("TCheckbutton", background=C_GRIS_CLR, foreground=C_TEXTO,
                    font=("Segoe UI", 10))
        s.configure("TScrollbar",   background=C_GRIS_MED)

        s.configure("Accent.TButton",
                    background=C_AZUL_MED, foreground=C_BLANCO,
                    font=("Segoe UI", 11, "bold"), padding=[10, 6], relief="flat")
        s.map("Accent.TButton",
              background=[("active", C_AZUL_CLR), ("disabled", C_GRIS_MED)],
              foreground=[("disabled", C_GRIS_OBS)])

        s.configure("Small.TButton",
                    background=C_GRIS_MED, foreground=C_AZUL,
                    font=("Segoe UI", 9), padding=[6, 4], relief="flat")
        s.map("Small.TButton",
              background=[("active", C_AZUL_CLR)],
              foreground=[("active", C_BLANCO)])

        s.configure("Treeview",
                    background=C_BLANCO, fieldbackground=C_BLANCO,
                    foreground=C_TEXTO, font=("Segoe UI", 9), rowheight=24)
        s.configure("Treeview.Heading",
                    background=C_AZUL, foreground=C_BLANCO,
                    font=("Segoe UI", 9, "bold"))
        s.map("Treeview", background=[("selected", C_AZUL_CLR)])

        s.configure("green.Horizontal.TProgressbar",
                    troughcolor=C_GRIS_MED, background=C_VERDE,
                    lightcolor=C_VERDE, darkcolor=C_VERDE)

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    def _build_header(self):
        hdr = tk.Frame(self, bg=C_AZUL, height=60)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="📦  Sistema de Optimización de Rutas CVRPTW",
                 bg=C_AZUL, fg=C_BLANCO,
                 font=("Segoe UI", 14, "bold")).pack(side="left", padx=20, pady=10)
        # Botón de ayuda (?)
        btn_ayuda = tk.Button(hdr, text=" ? ", bg=C_AZUL_MED, fg=C_BLANCO,
                              font=("Segoe UI", 11, "bold"),
                              relief="flat", cursor="hand2", bd=0,
                              command=self._show_bienvenida)
        btn_ayuda.pack(side="right", padx=12, pady=10)
        tk.Label(hdr, text="Distribución Última Milla — Santiago de Chile",
                 bg=C_AZUL, fg=C_GRIS_MED,
                 font=("Segoe UI", 10)).pack(side="right", padx=4)

    # ------------------------------------------------------------------
    # Notebook
    # ------------------------------------------------------------------
    def _build_notebook(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(6, 0))

        self.tab_datos      = ttk.Frame(self.nb)
        self.tab_resultados = ttk.Frame(self.nb)
        self.tab_mapa       = ttk.Frame(self.nb)
        self.tab_sens       = ttk.Frame(self.nb)

        self.nb.add(self.tab_datos,      text="  1 · Cargar Datos y Ejecutar  ")
        self.nb.add(self.tab_resultados, text="  2 · Resultados y KPIs  ")
        self.nb.add(self.tab_mapa,       text="  3 · Mapa de Rutas  ")
        self.nb.add(self.tab_sens,       text="  4 · Análisis de Sensibilidad  ")

        self._build_tab_datos()
        self._build_tab_resultados()
        self._build_tab_mapa()
        self._build_tab_sens()

    # ------------------------------------------------------------------
    # Log bar inferior
    # ------------------------------------------------------------------
    def _build_log_bar(self):
        global _gui_log_widget
        frame = tk.Frame(self, bg=C_AZUL, height=110)
        frame.pack(fill="x", side="bottom")
        frame.pack_propagate(False)

        tk.Label(frame, text="Log de ejecución", bg=C_AZUL, fg=C_GRIS_MED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=8, pady=(4, 0))

        txt = tk.Text(frame, bg="#0D1B2A", fg="#A8D8FF",
                      font=("Consolas", 8), wrap="word",
                      state="disabled", height=5, bd=0, relief="flat")
        sb = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(0, 4), pady=4)
        txt.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        _gui_log_widget = txt
        _gui_handler.widget = txt

        self.status_var = tk.StringVar(value="Listo.")
        tk.Label(self, textvariable=self.status_var,
                 bg=C_GRIS_MED, fg=C_AZUL,
                 font=("Segoe UI", 9), anchor="w", padx=8).pack(
            fill="x", side="bottom", ipady=3)

    def _set_status(self, msg):
        self.status_var.set(msg)
        _gui_logger.info(msg)
        self.update_idletasks()

    # ==================================================================
    # PESTAÑA 1 — CARGAR DATOS Y EJECUTAR
    # ==================================================================
    def _build_tab_datos(self):
        outer = ttk.Frame(self.tab_datos)
        outer.pack(fill="both", expand=True, padx=12, pady=8)

        # ---- columna izquierda: modos + params ----
        left = ttk.Frame(outer)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        # MODOS — radio buttons en la misma línea
        modos_frame = ttk.LabelFrame(left, text="Modo de carga de datos")
        modos_frame.pack(fill="x", pady=(0, 6))

        self.modo_var = tk.StringVar(value="instancia")
        radios_row = ttk.Frame(modos_frame)
        radios_row.pack(fill="x", padx=8, pady=6)
        for val, lbl in [("instancia", "B — Instancia de prueba"),
                          ("nuevo",     "A — Archivos propios (CSV + Excel)")]:
            ttk.Radiobutton(radios_row, text=lbl, variable=self.modo_var,
                            value=val, command=self._on_modo_change).pack(
                side="left", padx=10)

        # Contenedor que alterna entre paneles A / B / C
        self.modo_container = ttk.Frame(modos_frame)
        self.modo_container.pack(fill="x", padx=8, pady=(0, 6))

        # Panel A
        self.panel_a = ttk.LabelFrame(self.modo_container,
                                      text="Archivos para Modo A — Datos propios")
        self.ventas_var  = tk.StringVar()
        self.detalle_var = tk.StringVar()
        self._file_row(self.panel_a, "Ventas (CSV):", self.ventas_var,
                       lambda: self._browse_file("ventas_var", [("CSV", "*.csv")]))
        self._file_row(self.panel_a, "Detalle (Excel):", self.detalle_var,
                       lambda: self._browse_file("detalle_var",
                                                  [("Excel", "*.xlsx *.xls")]))
        fecha_a = ttk.Frame(self.panel_a)
        fecha_a.pack(fill="x", padx=4, pady=4)
        ttk.Label(fecha_a, text="Fecha despacho (YYYY-MM-DD):").pack(
            side="left", padx=4)
        self.fecha_var = tk.StringVar(value="2026-12-02")
        ttk.Entry(fecha_a, textvariable=self.fecha_var, width=13).pack(
            side="left", padx=4)

        # Panel B
        self.panel_b = ttk.LabelFrame(self.modo_container,
                                      text="Instancia de prueba generada (Modo B)")
        instancias = self._listar_instancias()
        self.inst_var = tk.StringVar(value=instancias[0] if instancias else "")
        b_row = ttk.Frame(self.panel_b)
        b_row.pack(fill="x", padx=8, pady=8)
        ttk.Label(b_row, text="Seleccione instancia:",
                  font=("Segoe UI", 10)).pack(side="left", padx=4)
        ttk.Combobox(b_row, textvariable=self.inst_var,
                     values=instancias, state="readonly", width=22).pack(
            side="left", padx=6)
        ttk.Label(b_row, text="(coordenadas y ventanas de tiempo ya incluidas)",
                  font=("Segoe UI", 8), foreground=C_GRIS_OBS).pack(
            side="left", padx=8)

        # PARÁMETROS con tooltips
        params_frame = ttk.LabelFrame(left, text="Parámetros del modelo")
        params_frame.pack(fill="x", pady=(0, 8))

        self.p = {}
        param_defs = [
            ("Q",            "Capacidad vehículo (kg)",       "750",
             "Peso máximo que puede cargar cada camión.\nValor típico para furgón Suzuki APV: 750 kg."),
            ("c_km",         "Costo por km (CLP)",            "220",
             "Costo operativo por cada kilómetro recorrido.\nIncluye combustible y desgaste del vehículo."),
            ("c_fijo",       "Costo fijo vehículo (CLP/día)", "65000",
             "Costo fijo diario por usar un vehículo.\nIncluye arriendo, conductor y seguro."),
            ("alpha",        "Penalización atraso (CLP/min)", "83.33",
             "Costo por cada minuto de entrega fuera de la ventana de tiempo.\n83.33 CLP/min equivale a $5.000/hora."),
            ("velocidad",    "Velocidad promedio (km/h)",     "25",
             "Velocidad urbana promedio asumida para calcular tiempos de viaje.\nRecomendado: 25 km/h para Santiago."),
            ("t_servicio",   "Tiempo de servicio (min)",      "15",
             "Minutos que toma la entrega en cada cliente:\ndescarga, firma y trámites."),
            ("m_veh",        "Máximo de vehículos",           "10",
             "Número máximo de vehículos disponibles en la flota.\nEl modelo usará solo los necesarios."),
            ("deposito_lat", "Depósito latitud",              "-33.4569",
             "Latitud GPS del punto de despacho (bodega/depósito).\nDefault: Estación Central, Santiago."),
            ("deposito_lon", "Depósito longitud",             "-70.6483",
             "Longitud GPS del punto de despacho (bodega/depósito).\nDefault: Estación Central, Santiago."),
        ]
        cols = ttk.Frame(params_frame)
        cols.pack(fill="x", padx=8, pady=4)
        for i, (key, lbl, default, tip) in enumerate(param_defs):
            row_i, col_offset = divmod(i, 3)
            lbl_w = tk.Label(cols, text=lbl + ":", bg=C_GRIS_CLR, fg=C_TEXTO,
                             font=("Segoe UI", 9), anchor="e", width=22,
                             cursor="question_arrow")
            lbl_w.grid(row=row_i, column=col_offset * 2,
                       padx=4, pady=3, sticky="e")
            _Tooltip(lbl_w, tip)
            var = tk.StringVar(value=default)
            self.p[key] = var
            entry = ttk.Entry(cols, textvariable=var, width=10)
            entry.grid(row=row_i, column=col_offset * 2 + 1,
                       padx=4, pady=3, sticky="w")
            _Tooltip(entry, tip)

        # MÉTODO
        met_frame = ttk.LabelFrame(left, text="Método de resolución")
        met_frame.pack(fill="x", pady=(0, 8))
        self.metodo_var = tk.StringVar(value="vns")
        metodos = [
            ("exacto", "Solver exacto (CBC/MIP)",
             "Encuentra la solución óptima garantizada.\nMás lento; recomendado solo para ≤30 clientes."),
            ("vns",    "VNS — metaheurístico (rápido)",
             "Algoritmo de búsqueda de vecindario variable.\nRápido y de buena calidad; recomendado para uso operativo."),
            ("ambos",  "Ambos métodos (comparar)",
             "Ejecuta exacto y VNS y muestra la diferencia entre ambas soluciones."),
        ]
        for val, lbl, tip in metodos:
            rb = ttk.Radiobutton(met_frame, text=lbl, variable=self.metodo_var,
                                 value=val)
            rb.pack(anchor="w", padx=12, pady=2)
            _Tooltip(rb, tip)

        # DISTANCIAS
        dist_frame = ttk.LabelFrame(left, text="Cálculo de distancias")
        dist_frame.pack(fill="x", pady=(0, 8))
        self.distancia_var = tk.StringVar(value="haversine")
        dist_opts = [
            ("haversine", "Haversine — offline (recomendado)",
             "Distancia en línea recta ajustada por la curvatura terrestre.\n"
             "No requiere internet. Usa el parámetro de velocidad para calcular tiempos."),
            ("osrm",      "OSRM — rutas reales (requiere internet)",
             "Consulta el servidor público router.project-osrm.org.\n"
             "Devuelve distancias y tiempos reales por calles.\n"
             "El parámetro 'Velocidad' se ignora cuando OSRM está activo."),
        ]
        for val, lbl, tip in dist_opts:
            rb = ttk.Radiobutton(dist_frame, text=lbl,
                                 variable=self.distancia_var, value=val)
            rb.pack(anchor="w", padx=12, pady=2)
            _Tooltip(rb, tip)

        # BOTÓN + PROGRESS
        run_frame = ttk.Frame(left)
        run_frame.pack(fill="x", pady=4)
        self.btn_run = ttk.Button(run_frame, text="▶  OPTIMIZAR RUTAS",
                                  style="Accent.TButton",
                                  command=self._ejecutar_optimizacion)
        self.btn_run.pack(fill="x", ipady=6)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress = ttk.Progressbar(run_frame, variable=self.progress_var,
                                        maximum=100,
                                        style="green.Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=(6, 0))
        self.progress_lbl = ttk.Label(run_frame, text="",
                                      foreground=C_GRIS_OBS,
                                      font=("Segoe UI", 9))
        self.progress_lbl.pack(anchor="w")

        # ---- columna derecha: preview ----
        right = ttk.LabelFrame(outer, text="Vista previa de datos cargados")
        right.pack(side="right", fill="both", expand=True)

        self.preview_tree = self._make_tree(right, [])
        self.preview_tree.pack(fill="both", expand=True, padx=4, pady=4)

        self._on_modo_change()

    def _file_row(self, parent, label, var, cmd):
        f = ttk.Frame(parent)
        f.pack(fill="x", padx=4, pady=2)
        ttk.Label(f, text=label, width=18).pack(side="left")
        ttk.Entry(f, textvariable=var, width=30).pack(side="left", padx=4)
        ttk.Button(f, text="Examinar", style="Small.TButton",
                   command=cmd).pack(side="left")

    def _browse_file(self, var_name, filetypes):
        path = filedialog.askopenfilename(filetypes=filetypes)
        if path:
            getattr(self, var_name).set(path)
            self._cargar_preview(path)

    def _listar_instancias(self):
        inst_dir = ROOT / "instancias"
        if not inst_dir.exists():
            return ["(sin instancias)"]
        ids = []
        for f in sorted(inst_dir.glob("ventas_instancia_*.csv")):
            import re
            m = re.search(r"ventas_instancia_(.+)\.csv", f.name)
            if m:
                ids.append(m.group(1))
        return ids if ids else ["(sin instancias)"]

    def _on_modo_change(self):
        modo = self.modo_var.get()
        # Ocultar todos los paneles y mostrar solo el activo
        for panel in (self.panel_a, self.panel_b):
            panel.pack_forget()
        if modo == "nuevo":
            self.panel_a.pack(fill="x")
        else:
            self.panel_b.pack(fill="x")

    def _cargar_preview(self, path):
        try:
            path = Path(path)
            if path.suffix.lower() in (".xlsx", ".xls"):
                df = pd.read_excel(path, nrows=10)
            else:
                df = pd.read_csv(path, nrows=10, encoding="utf-8-sig")
            self._poblar_tree(self.preview_tree, df)
        except Exception as e:
            self._set_status(f"No se pudo cargar preview: {e}")

    # ------------------------------------------------------------------
    # EJECUCIÓN EN HILO
    # ------------------------------------------------------------------
    def _ejecutar_optimizacion(self):
        self.btn_run.configure(state="disabled")
        self.progress_var.set(0)
        self._resultado_exacto = None
        self._resultado_vns    = None
        self._df_geo           = None
        self._t_inicio_opt     = datetime.now()
        self._timer_id         = None
        self._actualizar_timer_btn()
        _run_in_thread(self._pipeline_optimizacion)

    def _actualizar_timer_btn(self):
        if not hasattr(self, "_t_inicio_opt") or self._t_inicio_opt is None:
            return
        elapsed = int((datetime.now() - self._t_inicio_opt).total_seconds())
        self.btn_run.configure(text=f"⏳  Optimizando... ({elapsed}s)")
        self._timer_id = self.after(1000, self._actualizar_timer_btn)

    def _pipeline_optimizacion(self):
        try:
            self._prog(5, "Cargando módulos...")
            from modulos.m2_geo import procesar_geografico
            from modulos.m3_prioridad import procesar_prioridades
            from modulos.m4_3_soft import ParametrosSoft, resolver_cvrptw_soft
            from modulos.m4_4_vns import resolver_vns
            from modulos.m6_mapa import generar_mapa

            modo   = self.modo_var.get()
            metodo = self.metodo_var.get()

            params = self._leer_params_gui()
            deposito = (float(self.p["deposito_lat"].get()),
                        float(self.p["deposito_lon"].get()))
            params_soft = ParametrosSoft(
                Q               = params["Q"],
                c_km            = params["c_km"],
                c_fijo_vehiculo = params["c_fijo"],
                alpha_clp_min   = params["alpha"],
                beta_clp_min    = params["alpha"],
                t_servicio_min  = params["t_servicio"],
                M_veh           = int(params["m_veh"]),
            )

            self._prog(15, "Leyendo datos de entrada...")

            if modo == "instancia":
                df_prio, dist, tiempo, ventanas, df_geo = self._cargar_instancia(
                    params_soft, deposito)
            elif modo == "nuevo":
                df_prio, dist, tiempo, ventanas, df_geo = self._cargar_nuevo(
                    params_soft, deposito,
                    procesar_geografico, procesar_prioridades)

            self._df_geo = df_geo
            self._prog(40, "Datos listos. Iniciando optimización...")

            ts = _ahora_str()
            MAPAS_DIR.mkdir(exist_ok=True)

            if metodo in ("exacto", "ambos"):
                self._prog(45, "Ejecutando solver exacto (CBC)...")
                self._resultado_exacto = resolver_cvrptw_soft(
                    df_prio, dist, tiempo, params=params_soft,
                    ventanas_tiempo=ventanas,
                    fecha_operacion=self.fecha_var.get())
                self._prog(65, "Solver exacto completado.")
                mapa_e = MAPAS_DIR / f"mapa_exacto_{ts}.html"
                generar_mapa(self._resultado_exacto, df_geo, deposito,
                             mapa_e, titulo="Exacto — Rutas CVRPTW",
                             usar_osrm=self.distancia_var.get() == "osrm")
                self._mapa_exacto_path = mapa_e

            if metodo in ("vns", "ambos"):
                self._prog(70, "Ejecutando VNS...")
                self._resultado_vns = resolver_vns(
                    df_prio, dist, tiempo, params=params_soft,
                    ventanas_tiempo=ventanas,
                    fecha_operacion=self.fecha_var.get(),
                    tiempo_max_seg=300.0, semilla=42)
                self._prog(90, "VNS completado.")
                mapa_v = MAPAS_DIR / f"mapa_vns_{ts}.html"
                generar_mapa(self._resultado_vns, df_geo, deposito,
                             mapa_v, titulo="VNS — Rutas CVRPTW",
                             usar_osrm=self.distancia_var.get() == "osrm")
                self._mapa_vns_path = mapa_v

            self._prog(100, "¡Optimización completada!")
            self.after(0, self._post_optimizacion)

        except Exception as e:
            tb = traceback.format_exc()
            _gui_logger.error(f"Error en pipeline: {e}\n{tb}")
            self.after(0, lambda: messagebox.showerror(
                "Error de ejecución",
                f"Ocurrió un error durante la optimización:\n\n{e}\n\n"
                "Revise el log de ejecución para más detalles."))
            self.after(0, lambda: self.btn_run.configure(
                state="normal", text="▶  OPTIMIZAR RUTAS"))

    def _post_optimizacion(self):
        # Detener timer y restaurar botón
        if hasattr(self, "_timer_id") and self._timer_id:
            self.after_cancel(self._timer_id)
            self._timer_id = None
        self._t_inicio_opt = None
        self.btn_run.configure(state="normal", text="▶  OPTIMIZAR RUTAS")
        self._actualizar_tab_resultados()
        self._actualizar_tab_mapa()
        self.nb.select(self.tab_resultados)

    def _prog(self, pct, msg=""):
        self.after(0, lambda: self.progress_var.set(pct))
        self.after(0, lambda: self.progress_lbl.configure(text=msg))
        self._set_status(msg)

    def _leer_params_gui(self):
        return {k: float(v.get()) for k, v in self.p.items()
                if k not in ("deposito_lat", "deposito_lon", "m_veh")} | \
               {"m_veh": int(self.p["m_veh"].get())}

    # ---- Cargadores de datos por modo ----
    def _cargar_instancia(self, params_soft, deposito):
        from correr_instancias import (
            _construir_df_ordenes, _agregar_coordenadas,
            _construir_ventanas, INSTANCIAS_DIR, FECHA_OP, CAPACIDAD_KG)
        from modulos.m2_geo import procesar_geografico
        from modulos.m3_prioridad import procesar_prioridades

        inst_id = self.inst_var.get()
        ventas_path  = INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv"
        detalle_path = INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv"
        geo_path     = INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv"

        df_ordenes    = _construir_df_ordenes(ventas_path, detalle_path, CAPACIDAD_KG)
        df_con_coords = _agregar_coordenadas(df_ordenes, geo_path)

        df_geo, dist, tiempo = procesar_geografico(
            df_con_coords,
            coordenadas_deposito=deposito,
            metodo_distancia=self.distancia_var.get(),
            velocidad_kmh=float(self.p["velocidad"].get()),
            geocodificar=False)

        df_prio, _ = procesar_prioridades(
            df_geo, fecha_operacion=FECHA_OP, incluir_pendientes=False)

        ventanas = _construir_ventanas(df_geo, geo_path)
        return df_prio, dist, tiempo, ventanas, df_geo

    def _cargar_nuevo(self, params_soft, deposito,
                      procesar_geografico, procesar_prioridades):
        from modulos.m1_ingesta import cargar_ordenes_del_dia
        if not self.ventas_var.get() or not self.detalle_var.get():
            raise ValueError("Debe seleccionar los archivos de ventas y detalle (Modo A).")
        df_ordenes = cargar_ordenes_del_dia(
            self.fecha_var.get(),
            ruta_ventas=Path(self.ventas_var.get()),
            ruta_detalle=Path(self.detalle_var.get()),
            capacidad_vehiculo=params_soft.Q)
        if df_ordenes.empty:
            raise ValueError(f"Sin órdenes para la fecha {self.fecha_var.get()}.")
        self.after(0, lambda: self._poblar_tree(self.preview_tree, df_ordenes.head(10)))
        df_geo, dist, tiempo = procesar_geografico(
            df_ordenes, coordenadas_deposito=deposito,
            metodo_distancia=self.distancia_var.get(),
            velocidad_kmh=float(self.p["velocidad"].get()),
            geocodificar=True)
        df_prio, _ = procesar_prioridades(
            df_geo, fecha_operacion=self.fecha_var.get())
        ventanas = None
        return df_prio, dist, tiempo, ventanas, df_geo

    # ==================================================================
    # PESTAÑA 2 — RESULTADOS Y KPIs
    # ==================================================================
    def _build_tab_resultados(self):
        self.res_outer = ttk.Frame(self.tab_resultados)
        self.res_outer.pack(fill="both", expand=True, padx=12, pady=8)
        self._placeholder_tab(
            self.res_outer,
            icono="📊",
            titulo="Sin resultados aún",
            instruccion="Ve a la pestaña  1 · Cargar Datos y Ejecutar,\n"
                        "configura los parámetros y pulsa  ▶ OPTIMIZAR RUTAS.",
        )

    def _actualizar_tab_resultados(self):
        for w in self.res_outer.winfo_children():
            w.destroy()

        resultados = []
        if self._resultado_exacto:
            resultados.append(("Solver Exacto", self._resultado_exacto))
        if self._resultado_vns:
            resultados.append(("VNS", self._resultado_vns))
        if not resultados:
            return

        # Canvas con scroll
        canvas = tk.Canvas(self.res_outer, bg=C_GRIS_CLR, highlightthickness=0)
        sb     = ttk.Scrollbar(self.res_outer, orient="vertical",
                               command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(canvas)
        canvas_win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_resize(event):
            canvas.itemconfig(canvas_win, width=event.width)
        canvas.bind("<Configure>", _on_resize)
        inner.bind("<Configure>",
                   lambda e: canvas.configure(
                       scrollregion=canvas.bbox("all")))

        for metodo_lbl, res in resultados:
            # ---- Tarjetas de KPIs ----
            sec = ttk.LabelFrame(inner, text=f"KPIs — {metodo_lbl}")
            sec.pack(fill="x", pady=(0, 10), padx=4)

            kpis = [
                ("Costo Total",      _fmt_clp(res.costo_total_clp),    C_AZUL),
                ("Km Totales",       f"{res.km_totales:.1f} km",       C_AZUL_MED),
                ("Vehículos",        str(res.vehiculos_usados),         C_VERDE),
                ("Clientes",         str(res.clientes_atendidos),       C_VERDE),
                ("Con Atraso",       str(res.clientes_con_atraso),      C_NARANJA if res.clientes_con_atraso else C_VERDE),
                ("Ocupación",        _fmt_pct(res.carga_promedio_pct),  C_AZUL_MED),
                ("Densidad",         f"{res.clientes_atendidos/(res.km_totales or 1):.3f} ent/km", C_AZUL),
                ("Costo/pedido",     _fmt_clp(res.costo_total_clp/(res.clientes_atendidos or 1)), C_AZUL),
                ("Tiempo solver",    f"{res.tiempo_resolucion_seg:.1f} s", C_GRIS_OBS),
                ("Gap MIP",          f"{res.gap_optimalidad_pct:.1f}%"
                                     if res.gap_optimalidad_pct else "óptimo", C_GRIS_OBS),
            ]
            cards = ttk.Frame(sec)
            cards.pack(fill="x", padx=8, pady=6)
            for i, (lbl, val, color) in enumerate(kpis):
                card = tk.Frame(cards, bg=color, bd=0, relief="flat")
                card.grid(row=0, column=i, padx=4, pady=4,
                          ipadx=8, ipady=6, sticky="ew")
                tk.Label(card, text=val, bg=color, fg=C_BLANCO,
                         font=("Segoe UI", 12, "bold")).pack()
                tk.Label(card, text=lbl, bg=color, fg="#CCDDEE",
                         font=("Segoe UI", 8)).pack()
            for i in range(len(kpis)):
                cards.columnconfigure(i, weight=1)

            # ---- Tabla de rutas ----
            tbl_frame = ttk.LabelFrame(inner,
                                       text=f"Detalle de rutas — {metodo_lbl}")
            tbl_frame.pack(fill="x", pady=(0, 10), padx=4)

            cols_ruta = ("Vehículo", "Secuencia", "Clientes",
                         "Km", "Carga (kg)", "Utiliz.", "Atraso total (min)")
            tree = self._make_tree(tbl_frame, cols_ruta)
            tree.pack(fill="x", padx=4, pady=4)

            for ruta in res.rutas:
                seq_str = " → ".join(
                    ("DEP" if n == 0 else str(n))
                    for n in ruta.secuencia_nodos)
                n_cli  = len([n for n in ruta.secuencia_nodos if n != 0])
                q      = res.parametros.Q if res.parametros else 750
                util   = f"{ruta.carga_kg / q * 100:.0f}%"
                atraso = sum(getattr(ruta, "atraso_min", {}).values()) \
                         if hasattr(ruta, "atraso_min") else 0
                tree.insert("", "end", values=(
                    f"V{ruta.vehiculo_id}",
                    seq_str, n_cli,
                    f"{ruta.km_ruta:.1f}",
                    f"{ruta.carga_kg:.0f}",
                    util,
                    f"{atraso:.0f}"))

        # ---- Comparación si ambos métodos ----
        if self._resultado_exacto and self._resultado_vns:
            cmp_frame = ttk.LabelFrame(inner, text="Comparación Exacto vs VNS")
            cmp_frame.pack(fill="x", pady=(0, 10), padx=4)
            cols_cmp = ("Métrica", "Exacto", "VNS", "Diferencia", "Gap %")
            tree_cmp = self._make_tree(cmp_frame, cols_cmp)
            tree_cmp.pack(fill="x", padx=4, pady=4)
            e, v = self._resultado_exacto, self._resultado_vns

            def _gap(a, b):
                if a and a != 0:
                    return f"{(b - a) / a * 100:+.2f}%"
                return "N/A"

            for lbl, ve, vv in [
                ("Costo total (CLP)",   e.costo_total_clp,   v.costo_total_clp),
                ("Km totales",          e.km_totales,         v.km_totales),
                ("Vehículos usados",    e.vehiculos_usados,   v.vehiculos_usados),
                ("Clientes con atraso", e.clientes_con_atraso,v.clientes_con_atraso),
            ]:
                tree_cmp.insert("", "end", values=(
                    lbl,
                    f"{ve:,.2f}" if isinstance(ve, float) else ve,
                    f"{vv:,.2f}" if isinstance(vv, float) else vv,
                    f"{vv - ve:+,.2f}" if isinstance(ve, (int, float)) else "—",
                    _gap(ve, vv) if isinstance(ve, (int, float)) else "—"))

        # ---- Botones de exportación ----
        btn_row = ttk.Frame(inner)
        btn_row.pack(fill="x", pady=8, padx=4)
        ttk.Button(btn_row, text="📥  Exportar a Excel",
                   style="Accent.TButton",
                   command=self._exportar_excel).pack(
            side="left", padx=4)
        ttk.Button(btn_row, text="📊  Exportar CSV para Power BI",
                   style="Accent.TButton",
                   command=self._exportar_powerbi).pack(
            side="left", padx=4)

    # ==================================================================
    # PESTAÑA 3 — MAPA
    # ==================================================================
    def _build_tab_mapa(self):
        self.mapa_outer = ttk.Frame(self.tab_mapa)
        self.mapa_outer.pack(fill="both", expand=True, padx=12, pady=8)
        self._placeholder_tab(
            self.mapa_outer,
            icono="🗺",
            titulo="Mapa no generado aún",
            instruccion="El mapa se crea automáticamente al ejecutar la optimización.\n"
                        "Luego podrás abrirlo en el navegador con un solo clic.",
        )

    def _actualizar_tab_mapa(self):
        for w in self.mapa_outer.winfo_children():
            w.destroy()

        ttk.Label(self.mapa_outer,
                  text="Mapa de Rutas Generado",
                  font=("Segoe UI", 13, "bold"),
                  foreground=C_AZUL).pack(pady=(20, 8))
        ttk.Label(self.mapa_outer,
                  text="Los mapas HTML interactivos se abren en el navegador por defecto.\n"
                       "Incluyen depósito, rutas por color, popups con hora de llegada y KPIs.",
                  font=("Segoe UI", 10),
                  foreground=C_GRIS_OBS,
                  justify="center").pack(pady=(0, 20))

        btn_row = ttk.Frame(self.mapa_outer)
        btn_row.pack()

        self.mapa_sel_var = tk.StringVar(value="vns")
        opts = []
        if self._mapa_exacto_path:
            opts.append(("exacto", "Solver Exacto"))
        if self._mapa_vns_path:
            opts.append(("vns", "VNS"))

        for val, lbl in opts:
            path = self._mapa_exacto_path if val == "exacto" \
                   else self._mapa_vns_path
            ttk.Button(btn_row,
                       text=f"🗺  Abrir mapa {lbl} en navegador",
                       style="Accent.TButton",
                       command=lambda p=path: webbrowser.open(str(p))
                       ).pack(side="left", padx=8, ipady=6)

        if not opts:
            ttk.Label(self.mapa_outer,
                      text="(Sin mapas generados aún)",
                      foreground=C_GRIS_OBS).pack()
            return

        # Miniatura de la ruta como texto
        res = self._resultado_vns or self._resultado_exacto
        if res and res.rutas:
            info_frame = ttk.LabelFrame(self.mapa_outer, text="Resumen de rutas")
            info_frame.pack(fill="x", padx=20, pady=20)
            for ruta in res.rutas:
                n_cli = len([n for n in ruta.secuencia_nodos if n != 0])
                line  = (f"  V{ruta.vehiculo_id}: "
                         + " → ".join(str(n) for n in ruta.secuencia_nodos)
                         + f"   [{n_cli} clientes | {ruta.km_ruta:.1f} km | "
                           f"{ruta.carga_kg:.0f} kg]")
                ttk.Label(info_frame, text=line,
                          font=("Consolas", 9)).pack(anchor="w", padx=8, pady=1)

    # ==================================================================
    # PESTAÑA 4 — ANÁLISIS DE SENSIBILIDAD
    # ==================================================================
    def _build_tab_sens(self):
        outer = ttk.Frame(self.tab_sens)
        outer.pack(fill="both", expand=True, padx=12, pady=8)

        # Panel izquierdo: configuración
        left = ttk.Frame(outer)
        left.pack(side="left", fill="y", padx=(0, 8))

        # Texto explicativo
        desc_frame = tk.Frame(left, bg="#EAF2FB", bd=1, relief="solid")
        desc_frame.pack(fill="x", pady=(0, 8))
        tk.Label(desc_frame,
                 text="ℹ  Seleccione qué parámetros variar para evaluar su impacto en el "
                      "costo total.\nCada parámetro se varía de forma independiente usando "
                      "la instancia de 50 clientes.\nEl análisis puede tomar varios minutos.",
                 bg="#EAF2FB", fg=C_AZUL, font=("Segoe UI", 9),
                 justify="left", wraplength=340,
                 padx=10, pady=8).pack(anchor="w")
        tk.Label(desc_frame,
                 text="Instancia base: 50c_s45 · VNS · semilla 42",
                 bg="#EAF2FB", fg=C_GRIS_OBS, font=("Segoe UI", 8, "italic"),
                 padx=10, pady=4).pack(anchor="w", pady=(0, 6))

        param_check_frame = ttk.LabelFrame(left, text="Parámetros a variar — rango min / base / max")
        param_check_frame.pack(fill="x", pady=(0, 8))

        # Cabecera de columnas
        hdr = ttk.Frame(param_check_frame)
        hdr.pack(fill="x", padx=4, pady=(4, 0))
        for txt, w in [("Parámetro", 26), ("Mín", 7), ("Base", 7), ("Máx", 7), ("Paso", 7)]:
            tk.Label(hdr, text=txt, bg=C_GRIS_CLR, fg=C_AZUL,
                     font=("Segoe UI", 8, "bold"), width=w, anchor="center").pack(
                side="left", padx=2)

        # (key, etiqueta, min, base, max, paso, tooltip)
        params_sens = [
            ("Q",               "Capacidad vehicular (kg)",
             500, 750, 1000, 50,
             "Peso máximo que carga cada camión.\nBase del capstone: 750 kg."),
            ("velocidad_kmh",   "Velocidad promedio (km/h)",
             15, 25, 40, 5,
             "Velocidad urbana asumida para calcular tiempos.\nBase: 25 km/h."),
            ("c_km",            "Costo por km (CLP)",
             100, 220, 400, 20,
             "Costo operativo por km recorrido.\nBase: $220 CLP/km."),
            ("c_fijo_vehiculo", "Costo fijo vehículo (CLP/día)",
             30000, 65000, 100000, 5000,
             "Costo diario por activar un vehículo.\nBase: $65.000 CLP/día."),
            ("alpha_clp_min",   "Penalización atraso (CLP/min)",
             10, 83, 300, 10,
             "Multa por cada minuto de entrega fuera de ventana.\nBase: $83 CLP/min."),
            ("t_servicio_min",  "Tiempo de servicio (min/cliente)",
             5, 15, 30, 5,
             "Minutos de parada en cada entrega.\nBase: 15 min."),
            ("ancho_ventana_h", "Ancho ventana de tiempo (h)",
             1, 4, 8, 1,
             "Horas que tiene el cliente para recibir la entrega.\nBase: 4 horas."),
        ]

        self.sens_checks  = {}
        self.sens_sliders = {}   # key → (var_min, var_base, var_max, var_paso)

        for key, lbl, v_min, v_base, v_max, v_paso, tip in params_sens:
            row_f = ttk.Frame(param_check_frame)
            row_f.pack(fill="x", padx=4, pady=3)

            chk_var = tk.BooleanVar(value=True)
            self.sens_checks[key] = chk_var
            cb = ttk.Checkbutton(row_f, text=lbl, variable=chk_var, width=26)
            cb.pack(side="left")
            _Tooltip(cb, tip)

            vars_slider = []
            for val in (v_min, v_base, v_max, v_paso):
                sv = tk.StringVar(value=str(val))
                vars_slider.append(sv)
                e = ttk.Entry(row_f, textvariable=sv, width=7, justify="center")
                e.pack(side="left", padx=2)
                _Tooltip(e, tip)
            self.sens_sliders[key] = tuple(vars_slider)  # (min, base, max, paso)

        self.btn_sens = ttk.Button(left, text="▶  Ejecutar análisis",
                                   style="Accent.TButton",
                                   command=self._ejecutar_sensibilidad)
        self.btn_sens.pack(fill="x", pady=8, ipady=4)

        self.sens_prog_var = tk.DoubleVar(value=0)
        ttk.Progressbar(left, variable=self.sens_prog_var, maximum=100,
                        style="green.Horizontal.TProgressbar").pack(
            fill="x", pady=(0, 4))
        self.sens_prog_lbl = ttk.Label(left, text="", foreground=C_GRIS_OBS,
                                       font=("Segoe UI", 8))
        self.sens_prog_lbl.pack(anchor="w")

        ttk.Button(left, text="💾  Exportar CSV",
                   style="Small.TButton",
                   command=self._exportar_sens_csv).pack(fill="x", pady=2)

        # Panel derecho: resultados
        right = ttk.Frame(outer)
        right.pack(side="right", fill="both", expand=True)

        tabla_frame = ttk.LabelFrame(right, text="Resultados")
        tabla_frame.pack(fill="both", expand=True, pady=(0, 4))

        cols_sens = ("Parámetro", "Valor", "Costo Total", "Km", "Vehículos", "Δ Costo %")
        self.sens_tree = self._make_tree(tabla_frame, cols_sens)
        self.sens_tree.pack(fill="both", expand=True, padx=4, pady=4)

        grafico_frame = ttk.LabelFrame(right, text="Impacto por parámetro (rango Δ%)")
        grafico_frame.pack(fill="both", expand=False, ipady=4)
        self.sens_grafico_frame = grafico_frame
        self.sens_canvas = tk.Canvas(grafico_frame, height=140,
                                     bg=C_BLANCO, highlightthickness=0)
        self.sens_canvas.pack(fill="both", expand=True, padx=6, pady=4)
        self._sens_filas_cache = []
        self.sens_canvas.bind("<Configure>",
            lambda _: self._dibujar_grafico_sens(self._sens_filas_cache, None))

    def _ejecutar_sensibilidad(self):
        self.btn_sens.configure(state="disabled")
        self.sens_prog_var.set(0)
        for i in self.sens_tree.get_children():
            self.sens_tree.delete(i)
        _run_in_thread(self._pipeline_sensibilidad)

    def _pipeline_sensibilidad(self):
        try:
            from correr_instancias import (
                _construir_df_ordenes, _agregar_coordenadas,
                _construir_ventanas, INSTANCIAS_DIR, FECHA_OP, CAPACIDAD_KG)
            from modulos.m2_geo import procesar_geografico
            from modulos.m3_prioridad import procesar_prioridades
            from modulos.m4_3_soft import ParametrosSoft
            from modulos.m4_4_vns import resolver_vns

            inst_id       = "50c_s45"
            ventas_path   = INSTANCIAS_DIR / f"ventas_instancia_{inst_id}.csv"
            detalle_path  = INSTANCIAS_DIR / f"detalle_instancia_{inst_id}.csv"
            geo_path      = INSTANCIAS_DIR / f"geo_instancia_{inst_id}.csv"
            deposito      = (-33.4569, -70.6483)
            SEMILLA       = 42
            TIEMPO_MAX    = 120.0
            FECHA_OP_SENS = "2025-06-16"

            BASE = dict(Q=750.0, velocidad_kmh=25.0, c_km=220.0,
                        c_fijo_vehiculo=65000.0, alpha_clp_min=5000/60,
                        t_servicio_min=15.0, ancho_ventana_h=4.0)

            self._sens_prog(5, "Cargando instancia 50c_s45...")

            df_ordenes    = _construir_df_ordenes(ventas_path, detalle_path, CAPACIDAD_KG)
            df_con_coords = _agregar_coordenadas(df_ordenes, geo_path)
            df_geo, dist, tiempo_base = procesar_geografico(
                df_con_coords, coordenadas_deposito=deposito,
                metodo_distancia="haversine", velocidad_kmh=BASE["velocidad_kmh"],
                geocodificar=False)
            df_prio, _ = procesar_prioridades(
                df_geo, fecha_operacion=FECHA_OP_SENS, incluir_pendientes=False)
            ventanas_base = _construir_ventanas(df_geo, geo_path)

            def _reescalar(d, vel):
                return {k: (km / vel * 60) for k, km in d.items()}

            def _ajustar_ventanas(vb, ancho_h):
                if ancho_h == 4.0:
                    return vb
                ancho_m = ancho_h * 60
                return {n: (max(540.0, (a+b)/2 - ancho_m/2),
                            min(1140.0, (a+b)/2 + ancho_m/2))
                        for n, (a, b) in vb.items()}

            def _make_params(override):
                p = {k: v for k, v in BASE.items()
                     if k not in ("ancho_ventana_h", "velocidad_kmh")}
                p.update({k: v for k, v in override.items()
                           if k not in ("ancho_ventana_h", "velocidad_kmh")})
                return ParametrosSoft(
                    Q=p["Q"], c_km=p["c_km"],
                    c_fijo_vehiculo=p["c_fijo_vehiculo"],
                    alpha_clp_min=p["alpha_clp_min"],
                    beta_clp_min=p["alpha_clp_min"],
                    t_servicio_min=p["t_servicio_min"],
                    M_veh=20)

            self._sens_prog(10, "Ejecutando caso base...")
            res_base = resolver_vns(df_prio, dist, tiempo_base,
                                    params=_make_params({}),
                                    ventanas_tiempo=ventanas_base,
                                    fecha_operacion=FECHA_OP_SENS,
                                    tiempo_max_seg=TIEMPO_MAX, semilla=SEMILLA)
            costo_base = res_base.costo_total_clp

            filas_resultado = []

            activos = {k for k, v in self.sens_checks.items() if v.get()}
            valores_por_param = {}
            for k in activos:
                v_min, v_base, v_max, v_paso = (
                    float(sv.get()) for sv in self.sens_sliders[k])
                vals, cur = set(), v_min
                while cur <= v_max + 1e-9:
                    vals.add(round(cur, 4))
                    cur += v_paso
                vals.add(v_base)
                valores_por_param[k] = sorted(vals)
            total   = sum(len(v) for v in valores_por_param.values())
            corrida = 0

            for param, valores in valores_por_param.items():
                for valor in valores:
                    corrida += 1
                    pct = 10 + int(corrida / total * 85)
                    self._sens_prog(pct, f"[{corrida}/{total}] {param}={valor}")

                    if param == "velocidad_kmh":
                        tiempo_c   = _reescalar(dist, valor)
                        ventanas_c = ventanas_base
                    elif param == "ancho_ventana_h":
                        tiempo_c   = tiempo_base
                        ventanas_c = _ajustar_ventanas(ventanas_base, valor)
                    else:
                        tiempo_c   = tiempo_base
                        ventanas_c = ventanas_base

                    pr  = _make_params({param: valor})
                    res = resolver_vns(df_prio, dist, tiempo_c,
                                       params=pr,
                                       ventanas_tiempo=ventanas_c,
                                       fecha_operacion=FECHA_OP_SENS,
                                       tiempo_max_seg=TIEMPO_MAX, semilla=SEMILLA)
                    delta = ((res.costo_total_clp - costo_base) / costo_base * 100
                             if costo_base else 0)
                    fila = {"parametro": param, "valor": valor,
                            "costo_total": res.costo_total_clp,
                            "km_totales":  res.km_totales,
                            "vehiculos_usados": res.vehiculos_usados,
                            "delta_costo_pct": delta}
                    filas_resultado.append(fila)
                    self.after(0, lambda f=fila: self.sens_tree.insert(
                        "", "end", values=(
                            f["parametro"], f["valor"],
                            _fmt_clp(f["costo_total"]),
                            f"{f['km_totales']:.1f}",
                            f["vehiculos_usados"],
                            f"{f['delta_costo_pct']:+.2f}%")))

            self._sens_df = pd.DataFrame(filas_resultado)
            self._sens_prog(100, "Análisis completado.")
            self.after(0, lambda: self._dibujar_grafico_sens(filas_resultado, costo_base))
            self.after(0, lambda: self.btn_sens.configure(state="normal"))

        except Exception as e:
            tb = traceback.format_exc()
            _gui_logger.error(f"Error en sensibilidad: {e}\n{tb}")
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
            self.after(0, lambda: self.btn_sens.configure(state="normal"))

    def _sens_prog(self, pct, msg=""):
        self.after(0, lambda: self.sens_prog_var.set(pct))
        self.after(0, lambda: self.sens_prog_lbl.configure(text=msg))
        self._set_status(msg)

    def _dibujar_grafico_sens(self, filas, costo_base):
        """Dibuja un gráfico de barras horizontales con tkinter Canvas (sin matplotlib)."""
        from collections import defaultdict
        if filas:
            self._sens_filas_cache = filas
        cv = self.sens_canvas
        cv.delete("all")
        cv.update_idletasks()

        # Calcular rango Δ% por parámetro
        rangos = defaultdict(list)
        for f in filas:
            rangos[f["parametro"]].append(f["delta_costo_pct"])
        if not rangos:
            return
        params_ord = sorted(rangos, key=lambda k: max(rangos[k]) - min(rangos[k]),
                             reverse=True)
        vals = [max(rangos[p]) - min(rangos[p]) for p in params_ord]
        max_val = max(vals) if vals else 1

        W = cv.winfo_width()  or 400
        H = cv.winfo_height() or 140
        margin_l = 140          # espacio para etiquetas
        margin_r = 60           # espacio para valores
        margin_t = 10
        margin_b = 22
        n = len(params_ord)
        bar_area_h = H - margin_t - margin_b
        bar_h      = max(8, min(22, bar_area_h // max(n, 1) - 4))
        gap        = (bar_area_h - bar_h * n) / max(n, 1)
        bar_w_max  = W - margin_l - margin_r

        # Eje X etiqueta
        cv.create_text(W // 2, H - 4, text="Rango Δ costo (%)",
                       font=("Segoe UI", 7), fill=C_GRIS_OBS, anchor="s")

        for i, (param, val) in enumerate(zip(params_ord, vals)):
            y_center = margin_t + gap / 2 + i * (bar_h + gap) + bar_h / 2
            y0 = y_center - bar_h / 2
            y1 = y_center + bar_h / 2
            bar_w = int(bar_w_max * val / max_val)

            # Barra con color degradado según posición
            color = C_AZUL_MED if i == 0 else C_AZUL_CLR
            cv.create_rectangle(margin_l, y0, margin_l + bar_w, y1,
                                 fill=color, outline="")

            # Etiqueta izquierda (nombre parámetro)
            cv.create_text(margin_l - 5, y_center, text=param,
                           font=("Segoe UI", 8), fill=C_TEXTO, anchor="e")

            # Valor a la derecha de la barra
            cv.create_text(margin_l + bar_w + 4, y_center,
                           text=f"{val:.1f}%",
                           font=("Segoe UI", 8, "bold"), fill=C_AZUL, anchor="w")

    def _exportar_sens_csv(self):
        if self._sens_df is None or self._sens_df.empty:
            messagebox.showinfo("Sin datos", "Ejecuta el análisis de sensibilidad primero.")
            return
        REPORTES_DIR.mkdir(exist_ok=True)
        path = REPORTES_DIR / f"sensibilidad_{_ahora_str()}.csv"
        self._sens_df.to_csv(path, index=False)
        messagebox.showinfo("Exportado", f"CSV guardado en:\n{path}")

    # ==================================================================
    # EXPORTACIÓN
    # ==================================================================
    def _exportar_excel(self):
        resultados = []
        if self._resultado_exacto:
            resultados.append(("Exacto", self._resultado_exacto))
        if self._resultado_vns:
            resultados.append(("VNS", self._resultado_vns))
        if not resultados:
            messagebox.showinfo("Sin datos", "Ejecuta la optimización primero.")
            return

        REPORTES_DIR.mkdir(exist_ok=True)
        ts   = _ahora_str()
        path = REPORTES_DIR / f"resultados_{ts}.xlsx"

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for lbl, res in resultados:
                resumen = {
                    "Indicador": [
                        "Estado", "Costo total (CLP)", "Costo km (CLP)",
                        "Costo fijo (CLP)", "Costo penalización (CLP)",
                        "Km totales", "Vehículos usados", "Clientes atendidos",
                        "Clientes con atraso", "Ocupación promedio (%)",
                        "Tiempo resolución (s)", "Gap optimalidad (%)",
                    ],
                    "Valor": [
                        res.estado, res.costo_total_clp, res.costo_km_clp,
                        res.costo_fijo_clp, res.costo_penalizacion_clp,
                        res.km_totales, res.vehiculos_usados,
                        res.clientes_atendidos, res.clientes_con_atraso,
                        res.carga_promedio_pct, res.tiempo_resolucion_seg,
                        res.gap_optimalidad_pct,
                    ],
                }
                pd.DataFrame(resumen).to_excel(
                    writer, sheet_name=f"Resumen_{lbl}", index=False)

                rutas_rows = []
                for ruta in res.rutas:
                    seq = " → ".join(str(n) for n in ruta.secuencia_nodos)
                    q   = res.parametros.Q if res.parametros else 750
                    rutas_rows.append({
                        "Vehículo":        ruta.vehiculo_id,
                        "Secuencia":       seq,
                        "Km ruta":         ruta.km_ruta,
                        "Carga (kg)":      ruta.carga_kg,
                        "Utilización (%)": round(ruta.carga_kg / q * 100, 1),
                        "Costo km ruta":   ruta.costo_km_ruta,
                        "Retorno (min)":   getattr(ruta, "retorno_deposito_min", ""),
                        "Exceso jornada (min)": getattr(ruta, "exceso_jornada_min", ""),
                    })
                pd.DataFrame(rutas_rows).to_excel(
                    writer, sheet_name=f"Rutas_{lbl}", index=False)

            # Hoja comparación si hay ambos
            if self._resultado_exacto and self._resultado_vns:
                e, v = self._resultado_exacto, self._resultado_vns
                comp = {
                    "Métrica":       ["Costo total", "Km totales",
                                      "Vehículos", "Clientes con atraso",
                                      "Tiempo (s)"],
                    "Exacto":        [e.costo_total_clp, e.km_totales,
                                      e.vehiculos_usados, e.clientes_con_atraso,
                                      e.tiempo_resolucion_seg],
                    "VNS":           [v.costo_total_clp, v.km_totales,
                                      v.vehiculos_usados, v.clientes_con_atraso,
                                      v.tiempo_resolucion_seg],
                }
                comp["Gap %"] = [
                    round((v - e) / e * 100, 2) if e else None
                    for e, v in zip(comp["Exacto"], comp["VNS"])
                ]
                pd.DataFrame(comp).to_excel(
                    writer, sheet_name="Comparacion", index=False)

        messagebox.showinfo("Exportado", f"Excel guardado en:\n{path}")

    def _exportar_powerbi(self):
        resultados = []
        if self._resultado_exacto:
            resultados.append(("exacto", self._resultado_exacto))
        if self._resultado_vns:
            resultados.append(("vns", self._resultado_vns))
        if not resultados:
            messagebox.showinfo("Sin datos", "Ejecuta la optimización primero.")
            return

        REPORTES_DIR.mkdir(exist_ok=True)
        ts = _ahora_str()

        filas_resumen, filas_rutas, filas_kpis = [], [], []

        for lbl, res in resultados:
            q = res.parametros.Q if res.parametros else 750
            filas_resumen.append({
                "metodo": lbl,
                "estado": res.estado,
                "costo_total": res.costo_total_clp,
                "costo_km": res.costo_km_clp,
                "costo_fijo": res.costo_fijo_clp,
                "costo_penalizacion": res.costo_penalizacion_clp,
                "km_totales": res.km_totales,
                "vehiculos_usados": res.vehiculos_usados,
                "clientes_atendidos": res.clientes_atendidos,
                "clientes_con_atraso": res.clientes_con_atraso,
                "ocupacion_pct": res.carga_promedio_pct,
                "tiempo_seg": res.tiempo_resolucion_seg,
                "gap_pct": res.gap_optimalidad_pct,
            })
            filas_kpis.extend([
                {"metodo": lbl, "kpi": "costo_total", "valor": res.costo_total_clp},
                {"metodo": lbl, "kpi": "km_totales",  "valor": res.km_totales},
                {"metodo": lbl, "kpi": "vehiculos",   "valor": res.vehiculos_usados},
                {"metodo": lbl, "kpi": "con_atraso",  "valor": res.clientes_con_atraso},
                {"metodo": lbl, "kpi": "ocupacion_pct","valor": res.carga_promedio_pct},
                {"metodo": lbl, "kpi": "densidad",
                 "valor": res.clientes_atendidos / (res.km_totales or 1)},
                {"metodo": lbl, "kpi": "costo_por_pedido",
                 "valor": res.costo_total_clp / (res.clientes_atendidos or 1)},
            ])
            for ruta in res.rutas:
                for nodo in ruta.secuencia_nodos:
                    if nodo == 0:
                        continue
                    hora = None
                    atraso = 0.0
                    if hasattr(ruta, "inicio_servicio") and ruta.inicio_servicio:
                        hora = ruta.inicio_servicio.get(nodo)
                    if hasattr(ruta, "atraso_min") and ruta.atraso_min:
                        atraso = ruta.atraso_min.get(nodo, 0.0)
                    filas_rutas.append({
                        "metodo": lbl,
                        "vehiculo": ruta.vehiculo_id,
                        "nodo_id": nodo,
                        "km_ruta": ruta.km_ruta,
                        "carga_kg": ruta.carga_kg,
                        "utilizacion_pct": round(ruta.carga_kg / q * 100, 1),
                        "hora_llegada_min": hora,
                        "atraso_min": atraso,
                    })

        for nombre, filas in [("resumen", filas_resumen),
                               ("rutas_detalle", filas_rutas),
                               ("kpis", filas_kpis)]:
            path = REPORTES_DIR / f"{nombre}_{ts}.csv"
            pd.DataFrame(filas).to_csv(path, index=False)

        if self._sens_df is not None and not self._sens_df.empty:
            path = REPORTES_DIR / f"sensibilidad_{ts}.csv"
            self._sens_df.to_csv(path, index=False)

        messagebox.showinfo("Exportado",
                            f"CSVs guardados en:\n{REPORTES_DIR}\n\n"
                            "Archivos generados:\n"
                            f"  resumen_{ts}.csv\n"
                            f"  rutas_detalle_{ts}.csv\n"
                            f"  kpis_{ts}.csv"
                            + (f"\n  sensibilidad_{ts}.csv"
                               if self._sens_df is not None else ""))

    # ==================================================================
    # BIENVENIDA
    # ==================================================================
    def _show_bienvenida(self):
        dlg = tk.Toplevel(self)
        dlg.title("Bienvenido")
        dlg.geometry("560x420")
        dlg.configure(bg=C_AZUL)
        dlg.grab_set()
        dlg.resizable(False, False)

        tk.Label(dlg, text="📦  Sistema CVRPTW", bg=C_AZUL, fg=C_BLANCO,
                 font=("Segoe UI", 16, "bold")).pack(pady=(24, 4))
        tk.Label(dlg, text="Optimización de Distribución Última Milla",
                 bg=C_AZUL, fg=C_GRIS_MED,
                 font=("Segoe UI", 11)).pack(pady=(0, 18))

        txt = tk.Text(dlg, bg="#0D2137", fg="#A8D8FF",
                      font=("Segoe UI", 10), wrap="word",
                      bd=0, relief="flat", height=14, width=62,
                      state="normal")
        txt.insert("end",
            "INSTRUCCIONES RÁPIDAS\n"
            "─────────────────────────────────────────────\n\n"
            "1 · Cargar Datos y Ejecutar\n"
            "    • Modo A: cargue sus propios archivos CSV y Excel.\n"
            "    • Modo B: seleccione una instancia de prueba generada.\n"
            "    Configure los parámetros del modelo y pulse\n"
            "    '▶ OPTIMIZAR RUTAS'.\n\n"
            "2 · Resultados y KPIs\n"
            "    Vea tarjetas de KPIs, detalle de rutas y comparación\n"
            "    entre métodos. Exporte a Excel o CSV para Power BI.\n\n"
            "3 · Mapa de Rutas\n"
            "    Abra el mapa interactivo en su navegador.\n\n"
            "4 · Análisis de Sensibilidad\n"
            "    Seleccione parámetros y rangos; vea el impacto\n"
            "    en el costo total con gráfico de barras.\n"
        )
        txt.configure(state="disabled")
        txt.pack(padx=20, pady=(0, 16))

        ttk.Button(dlg, text="  Comenzar  ", style="Accent.TButton",
                   command=dlg.destroy).pack(pady=(0, 20), ipadx=10, ipady=4)

    # ==================================================================
    # UTILIDADES UI
    # ==================================================================
    def _placeholder_tab(self, parent, icono: str, titulo: str, instruccion: str):
        """Panel visual de estado vacío para pestañas que aún no tienen datos."""
        outer = tk.Frame(parent, bg=C_GRIS_CLR)
        outer.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(outer, text=icono, bg=C_GRIS_CLR,
                 font=("Segoe UI", 48)).pack(pady=(0, 8))
        tk.Label(outer, text=titulo, bg=C_GRIS_CLR, fg=C_AZUL,
                 font=("Segoe UI", 14, "bold")).pack(pady=(0, 4))
        tk.Label(outer, text=instruccion, bg=C_GRIS_CLR, fg=C_GRIS_OBS,
                 font=("Segoe UI", 10), justify="center").pack()
        tk.Label(outer, text="↑  Ve a la pestaña  1 · Cargar Datos y Ejecutar",
                 bg=C_GRIS_CLR, fg=C_AZUL_MED,
                 font=("Segoe UI", 10, "bold")).pack(pady=(12, 0))

    def _make_tree(self, parent, columns):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)

        if not columns:
            tree = ttk.Treeview(frame, show="headings", height=6)
            tree.pack(fill="both", expand=True)
            return tree

        sb_v = ttk.Scrollbar(frame, orient="vertical")
        sb_h = ttk.Scrollbar(frame, orient="horizontal")
        tree = ttk.Treeview(frame, columns=columns, show="headings",
                            height=6,
                            yscrollcommand=sb_v.set,
                            xscrollcommand=sb_h.set)
        sb_v.configure(command=tree.yview)
        sb_h.configure(command=tree.xview)
        sb_v.pack(side="right", fill="y")
        sb_h.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)

        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=max(80, len(col) * 9), anchor="center")
        return tree

    def _poblar_tree(self, tree, df: pd.DataFrame):
        tree["columns"] = list(df.columns)
        tree["show"]    = "headings"
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=max(80, len(col) * 9), anchor="center")
        for i in tree.get_children():
            tree.delete(i)
        for _, row in df.iterrows():
            tree.insert("", "end", values=list(row))


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        import matplotlib
        matplotlib.use("TkAgg")
    except ImportError:
        pass

    app = App()
    app.mainloop()
