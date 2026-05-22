# Last-Mile Delivery Route Optimization (CVRPTW) — Python — UDD

> Capstone Analytics project at **Universidad del Desarrollo (UDD)**.

## Description

This project solves a real-world **last-mile delivery optimization** problem for an
importing company operating in **Santiago, Chile**. The company faces several
operational pain points:

- Inefficient routing and high operational costs
- Failed / undelivered orders
- No KPIs to measure delivery performance
- Poor fleet management
- Unbalanced driver workloads

To address these issues, the solution formulates and solves a **Capacitated Vehicle
Routing Problem with Time Windows (CVRPTW)**, producing optimized delivery routes,
actionable KPIs, and management recommendations.

## Key Features

- **Mathematical optimization model** of the CVRPTW
- **VNS metaheuristic** + **CBC/MIP** exact solver (exact for small instances, VNS for operational scale)
- **GUI** for parameter input and result visualization
- **KPI dashboard** (total cost, km, vehicles, occupancy, density, cost per order)
- **Geospatial route mapping** over the city of Santiago
- **Sensitivity analysis** of model parameters
- **Excel / CSV / Power BI** export
- **Fleet renewal** recommendations
- **Driver shift and incentive** proposals

## Tech Stack

- **Python**
- **PuLP / CBC** — mathematical optimization solver
- **Tkinter** — graphical user interface
- **Folium** — interactive route maps
- **Pandas** / **NumPy** — data processing
- **Matplotlib** — plotting
- **Power BI** — business intelligence dashboards

## Objective

Minimize the **total operational cost**, including:

- Fleet acquisition and maintenance costs
- Driver labor costs
- Route distances (km)

## Architecture

```mermaid
flowchart TD
    subgraph ENTRADA["DATA INPUT"]
        A1[Sales CSV]
        A2[Order Detail Excel]
        A3[Product Catalog]
    end

    subgraph PROCESAMIENTO["DATA PROCESSING"]
        B[m1_ingesta.py - ingestion, cleaning, validation, consolidation]
        C[m2_geo.py - address geocoding and distance/time matrices]
        D[m3_prioridad.py - order priority and time windows]
    end

    subgraph OPTIMIZACION["OPTIMIZATION ENGINE"]
        E{Method selection}
        F[m4_3_soft.py - Exact solver MIP via PuLP/CBC, up to ~25 customers]
        G[m4_4_vns.py - VNS metaheuristic, full operational scale]
    end

    subgraph RESULTADOS["OUTPUT STRUCTURE"]
        H[Result - routes, total cost, km, vehicles, delays, time]
    end

    subgraph SALIDAS["OUTPUTS AND VISUALIZATION"]
        I[m6_mapa.py - interactive HTML map]
        J[Reports - Excel and CSV for Power BI]
        K[KPIs]
        L[analisis_sensibilidad.py - parametric sensitivity]
    end

    subgraph INTERFAZ["USER INTERFACE"]
        M[GUI.py]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    B --> C
    C --> D
    D --> E
    E -->|Small instances| F
    E -->|Medium and large instances| G
    F --> H
    G --> H
    H --> I
    H --> J
    H --> K
    H --> L
    M -->|Configure and run| B
    M -->|Show results| H
    M -->|Open maps| I
    M -->|Export| J
```

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Alvmunozr/Last-Mile-Delivery-Route-Optimization-CVRPTW-Python-UDD.git
cd Last-Mile-Delivery-Route-Optimization-CVRPTW-Python-UDD

# 2. (Recommended) Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the main application
python GUI.py
```

> **Note:** `tkinter` ships with the standard Python installation and is not installed via pip.

## Usage

1. Launch the GUI with `python GUI.py`.
2. **Load the input data** (sales, order details and product catalog).
3. **Set the parameters**: fleet size, vehicle capacity, time windows, optimization
   method (exact vs. VNS), and cost coefficients.
4. **Run the optimization**. The engine builds the routes and computes the KPIs.
5. **View the results**: optimized routes, total cost breakdown, KPIs and an
   interactive map of Santiago.
6. **Export** the results to Excel / CSV / Power BI for reporting.

For batch experiments use `correr_instancias.py`, and for parameter
sensitivity studies use `analisis_sensibilidad.py`.

## Project Structure

```
.
├── GUI.py                      # Main application — Tkinter GUI (entry point)
├── correr_instancias.py        # Batch runner over multiple instances
├── analisis_sensibilidad.py    # Parametric sensitivity analysis
├── m6_exportar_powerbi.py      # Export results to Power BI datasets
├── requirements.txt            # Python dependencies
├── modulos/                    # Core pipeline modules
│   ├── m1_ingesta.py           # Data ingestion, cleaning & validation
│   ├── m2_geo.py               # Geocoding + distance/time matrices
│   ├── m2_geo_map.py           # Geocoding map helper
│   ├── m3_prioridad.py         # Order priority & time windows
│   ├── m4_1_exacto.py          # Exact CVRP solver
│   ├── m4_2_tw.py              # Time-windows variant
│   ├── m4_3_soft.py            # Soft time-windows MIP solver (PuLP/CBC)
│   ├── m4_4_vns.py             # VNS metaheuristic
│   └── m6_mapa.py              # Interactive HTML route maps (Folium)
├── datos_ultima_milla/         # Input data (catalog, sales, order details)
├── instancias/                 # Generated test instances
├── instancias_de_prueba/       # CVRPLIB benchmark instances (.vrp) + scripts
├── power_bi/                   # Power BI export outputs
└── mapas/                      # Generated interactive HTML maps
```

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file
for details.
