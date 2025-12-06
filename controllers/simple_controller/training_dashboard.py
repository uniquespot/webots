# training_dashboard_live.py
"""
Live Dashboard for RL CSV logs (tabbed layout).
Drop-in replacement — robust and debug-friendly.
"""

import os
import math
import traceback
from pathlib import Path
import base64

import numpy as np
import pandas as pd
import dash
from dash import dcc, html, dash_table, State
from dash.dependencies import Input, Output
import plotly.graph_objs as go

# ----------------------- CONFIG -----------------------
DEFAULT_CSV = "C:/temp/controller_steps_20251202_180654.csv"   # change if needed
DEFAULT_CAMERA = "latest_camera.png"

DEFAULT_GRID = 40
DEFAULT_XY = 10.0
DEFAULT_INTERVAL = 2000  # ms

CSV_PATH = Path(os.environ.get("CONTROLLER_CSV", DEFAULT_CSV))
CAM_PATH = Path(os.environ.get("CAM_IMAGE", DEFAULT_CAMERA))

# Marker visual (cylinder)
MARKER_X = 0.0
MARKER_Y = 0.0
MARKER_RADIUS = 0.3
MARKER_HEIGHT = 4.0

# ----------------------- HELPERS -----------------------
def safe_read_csv(path: Path, nrows=None):
    """Return dataframe (or empty df) and print debug to terminal."""
    try:
        print(f"[dashboard] Attempting to read CSV: {path}")
        if not path.exists():
            print(f"[dashboard] CSV not found: {path}")
            return pd.DataFrame()
        df = pd.read_csv(path)
        if nrows is not None and nrows > 0:
            df = df.tail(nrows).copy()
        print(f"[dashboard] CSV loaded rows={len(df)}")
        return df
    except Exception as e:
        print("[dashboard] CSV read error:", e)
        traceback.print_exc()
        return pd.DataFrame()


def compute_bins(df, grid=40, xy_limit=10.0, x_col="x", y_col="y"):
    """Add x_bin, y_bin columns clipped to grid. Returns df (possibly empty)."""
    if df is None or df.empty or x_col not in df.columns or y_col not in df.columns:
        return pd.DataFrame()
    df2 = df.copy()
    # Keep only finite coords
    df2 = df2[np.isfinite(df2[x_col]) & np.isfinite(df2[y_col])]
    # Clip to XY limits
    df2 = df2[
        (df2[x_col] >= -xy_limit) & (df2[x_col] <= xy_limit) &
        (df2[y_col] >= -xy_limit) & (df2[y_col] <= xy_limit)
    ]
    if df2.empty:
        return df2
    # compute bins
    df2["x_bin"] = (((df2[x_col] + xy_limit) / (2 * xy_limit) * grid).astype(int)).clip(0, grid-1)
    df2["y_bin"] = (((df2[y_col] + xy_limit) / (2 * xy_limit) * grid).astype(int)).clip(0, grid-1)
    return df2


def heatmap_from_series(series_grouped, grid):
    """Return grid x grid numpy array (row = y, col = x) filled with nan if empty."""
    arr = np.full((grid, grid), np.nan, dtype=float)
    if series_grouped is None or getattr(series_grouped, "empty", True):
        return arr
    for (xb, yb), v in series_grouped.items():
        try:
            if 0 <= xb < grid and 0 <= yb < grid:
                arr[int(yb), int(xb)] = float(v)
        except Exception:
            continue
    return arr


def make_marker_surface():
    theta = np.linspace(0, 2*np.pi, 40)
    z_vals = np.linspace(0, MARKER_HEIGHT, 20)
    theta_grid, z_grid = np.meshgrid(theta, z_vals)
    x_cyl = MARKER_X + MARKER_RADIUS * np.cos(theta_grid)
    y_cyl = MARKER_Y + MARKER_RADIUS * np.sin(theta_grid)
    return go.Surface(x=x_cyl, y=y_cyl, z=z_grid, showscale=False, opacity=0.3,
                      colorscale=[[0,"cyan"],[1,"cyan"]])


# ----------------------- DASH APP -----------------------
app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server

app.layout = html.Div([
    html.H2("RL Training — Live Dashboard (Tabbed)", style={"marginTop":6}),

    # File controls
    html.Div([
        html.Label("CSV file:"),
        dcc.Input(id="csv-path", value=str(CSV_PATH), style={"width":"55%"}),
        html.Button("Reload", id="btn-reload", n_clicks=0),
        dcc.Upload(id="csv-upload", children=html.Button("Select CSV File"), multiple=False,
                   style={"marginLeft":"10px"}),
        html.Span("  "),
        html.Label("Camera:"),
        dcc.Input(id="cam-path", value=str(CAM_PATH), style={"width":"25%"}),
    ], style={"marginBottom":"8px"}),

    # Controls
    html.Div([
        html.Div([
            html.Label("Grid resolution:"),
            dcc.Slider(id="grid-slider", min=8, max=120, step=1, value=DEFAULT_GRID,
                       marks={8:"8",20:"20",40:"40",80:"80",120:"120"}, updatemode="drag"),
            html.Div(id="grid-out", style={"marginTop":"6px"})
        ], style={"width":"48%","display":"inline-block"}),

        html.Div([
            html.Label("XY limit (m):"),
            dcc.Input(id="xy-limit", value=str(DEFAULT_XY), type="number", step=1.0, style={"width":"80px"}),
            html.Span("  "),
            html.Label("Refresh (ms):"),
            dcc.Input(id="refresh-ms", value=str(DEFAULT_INTERVAL), type="number", step=250, style={"width":"80px"}),
            html.Span("  "),
            html.Label("Window rows (0=all):"),
            dcc.Input(id="window-rows", value="0", type="number", step=100, style={"width":"80px"}),
        ], style={"width":"48%","display":"inline-block","textAlign":"right"})
    ]),

    dcc.Interval(id="interval-component", interval=DEFAULT_INTERVAL, n_intervals=0),

    html.Hr(),

    dcc.Tabs(id="tabs", value="tab-heatmaps", children=[
        dcc.Tab(label="Heatmaps", value="tab-heatmaps", children=[
            html.Div([
                html.Div([dcc.Graph(id="reward-heatmap")], style={"width":"33%","display":"inline-block"}),
                html.Div([dcc.Graph(id="success-heatmap")], style={"width":"33%","display":"inline-block"}),
                html.Div([dcc.Graph(id="pixel-heatmap")], style={"width":"33%","display":"inline-block"})
            ])
        ]),
        dcc.Tab(label="3D Reward", value="tab-3d-reward", children=[
            dcc.Graph(id="reward-3d", style={"height": "90vh"}),
            dcc.Graph(id="reward-volume-3d", style={"height": "90vh"})
        ]),
        dcc.Tab(label="Trajectory 3D", value="tab-3d-traj", children=[
            dcc.Graph(id="trajectory-3d", style={"height": "90vh"})
        ]),
        dcc.Tab(label="Reward Tube 3D", value="tab-3d-tube", children=[
            dcc.Graph(id="tube-3d", style={"height": "90vh"})
        ]),
        dcc.Tab(label="Stats", value="tab-stats", children=[
            html.Pre(id="debug-output", style={"whiteSpace":"pre-wrap","fontSize":"12px","color":"#444"}),
            html.Div([
                html.Div([dcc.Graph(id="alt-scatter")], style={"width":"49%","display":"inline-block"}),
                html.Div([dcc.Graph(id="alt-hist")], style={"width":"49%","display":"inline-block"})
            ])
        ]),
        dcc.Tab(label="Episodes / Camera", value="tab-episodes", children=[
            html.Div([
                html.Div([
                    html.H4("Recent Episodes"),
                    dash_table.DataTable(id="recent-episodes",
                                         columns=[{"name":"episode","id":"episode"},
                                                  {"name":"steps","id":"steps"},
                                                  {"name":"bonus_success","id":"bonus_success"},
                                                  {"name":"stage","id":"stage"},
                                                  {"name":"termination","id":"termination"}],
                                         page_size=8)
                ], style={"width":"48%","display":"inline-block","verticalAlign":"top"}),
                html.Div([
                    html.H4("Camera preview"),
                    html.Img(id="camera-preview", src="", style={"maxWidth":"100%","border":"1px solid #ccc"})
                ], style={"width":"48%","display":"inline-block","textAlign":"center"})
            ])
        ])
    ])
], style={"margin":"10px 18px"})


# small helpers callbacks
@app.callback(Output("grid-out","children"), Input("grid-slider","value"))
def show_grid(v):
    return f"Grid: {v} × {v}"

@app.callback(Output("interval-component","interval"), Input("refresh-ms","value"))
def update_interval(v):
    try:
        return max(200, int(v))
    except Exception:
        return DEFAULT_INTERVAL

# CSV upload sets the csv-path input (so main callback will pick it up)
@app.callback(Output("csv-path","value"),
              Input("csv-upload","contents"), State("csv-upload","filename"),
              prevent_initial_call=True)
def upload_csv(contents, filename):
    if contents is None:
        return dash.no_update
    try:
        header, b64 = contents.split(",",1)
        data = base64.b64decode(b64)
        save_path = Path(filename).resolve()
        with open(save_path, "wb") as f:
            f.write(data)
        print("[dashboard] Uploaded file saved to:", save_path)
        return str(save_path)
    except Exception as e:
        print("[dashboard] Upload error:", e)
        return dash.no_update

# ----------------------- MAIN CALLBACK (wrapper + internal) -----------------------
# Outputs must match layout ids above (12 outputs)
OUTPUTS = [
    Output("reward-heatmap","figure"),
    Output("success-heatmap","figure"),
    Output("pixel-heatmap","figure"),
    Output("alt-scatter","figure"),
    Output("alt-hist","figure"),
    Output("reward-3d","figure"),
    Output("reward-volume-3d","figure"),
    Output("trajectory-3d","figure"),
    Output("tube-3d","figure"),
    Output("recent-episodes","data"),
    Output("camera-preview","src"),
    Output("debug-output","children"),
]

INPUTS = [
    Input("interval-component","n_intervals"),
    Input("grid-slider","value"),
    Input("xy-limit","value"),
    Input("csv-path","value"),
    Input("cam-path","value"),
    Input("window-rows","value"),
    Input("btn-reload","n_clicks")
]

@app.callback(OUTPUTS, INPUTS)
def update_all_wrapper(n_intervals, grid, xy_limit, csv_path, cam_path, window_rows, n_clicks):
    # defensive wrapper to capture exceptions and return safe debug message + visible error figs
    try:
        return update_all_internal(n_intervals, grid, xy_limit, csv_path, cam_path, window_rows, n_clicks)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print("============= CALLBACK ERROR =============")
        print(tb)
        print("==========================================")
        # create simple error figures explaining the issue
        err_fig = go.Figure().update_layout(title=f"Callback error: {e}")
        debug_text = f"Callback error:\n{e}\n\nTraceback:\n{tb}"
        # safe defaults: return same error fig for figure slots, empty table, empty image, and debug text
        return (err_fig, err_fig, err_fig, err_fig, err_fig, err_fig, err_fig, err_fig, err_fig, [], "", debug_text)


def update_all_internal(n_intervals, grid, xy_limit, csv_path, cam_path, window_rows, n_clicks):
    # Resolve paths & parse controls
    csvp = Path(csv_path) if csv_path else CSV_PATH
    camp = Path(cam_path) if cam_path else CAM_PATH

    print(f"[dashboard] update fired n={n_intervals} csv={csvp} window_rows={window_rows}")

    df_raw = safe_read_csv(csvp)
    if df_raw.empty:
        empty = go.Figure().update_layout(title=f"No CSV found or empty: {csvp}")
        debug = f"Loaded rows: 0\nCSV: {csvp}"
        return (empty, empty, empty, go.Figure(), go.Figure(), go.Figure(), go.Figure(), go.Figure(), go.Figure(), [], "", debug)

    # parse numeric controls
    try:
        grid = int(grid)
    except Exception:
        grid = DEFAULT_GRID
    try:
        xy_limit = float(xy_limit)
    except Exception:
        xy_limit = DEFAULT_XY
    try:
        window_rows = int(window_rows)
    except Exception:
        window_rows = 0

    # Filter window
    df = df_raw.tail(window_rows) if window_rows > 0 else df_raw.copy()

    # Ensure numeric conversions for used columns
    # (if CSV has strings, attempt coercion; safe errors become NaN)
    for col in ["x","y","z","reward","pixel_error","bonus_success","success","time","step","episode"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute binned df
    df_binned = compute_bins(df, grid=grid, xy_limit=xy_limit)

    # HEATMAPS
    # reward
    if not df_binned.empty and "reward" in df_binned.columns:
        grp_reward = df_binned.groupby(["x_bin","y_bin"])["reward"].mean()
        reward_arr = heatmap_from_series(grp_reward, grid)
    else:
        reward_arr = np.full((grid,grid), np.nan)

    # success/bonus_success
    success_arr = np.full((grid,grid), np.nan)
    if not df_binned.empty:
        if "bonus_success" in df_binned.columns:
            grp_s = df_binned.groupby(["x_bin","y_bin"])["bonus_success"].mean()
            success_arr = heatmap_from_series(grp_s, grid)
        elif "success" in df_binned.columns:
            grp_s = df_binned.groupby(["x_bin","y_bin"])["success"].mean()
            success_arr = heatmap_from_series(grp_s, grid)

    # pixel error
    if not df_binned.empty and "pixel_error" in df_binned.columns:
        grp_px = df_binned.groupby(["x_bin","y_bin"])["pixel_error"].mean()
        px_arr = heatmap_from_series(grp_px, grid)
    else:
        px_arr = np.full((grid,grid), np.nan)

    def heatmap_fig(arr, title):
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            zmin, zmax = 0.0, 1.0
        else:
            zmin, zmax = float(np.nanmin(finite)), float(np.nanmax(finite))
            if zmin == zmax:
                zmin -= 0.5; zmax += 0.5
        fig = go.Figure(data=go.Heatmap(z=arr, colorscale="Viridis", zmin=zmin, zmax=zmax))
        fig.update_layout(title=title, xaxis_title="x_bin", yaxis_title="y_bin", height=420)
        return fig

    reward_fig = heatmap_fig(reward_arr, "Average Reward")
    success_fig = heatmap_fig(success_arr, "Success / bonus_success")
    px_fig = heatmap_fig(px_arr, "Pixel Error")

    # ALTITUDE scatter & histogram
    alt_scatter = go.Figure()
    alt_hist = go.Figure()
    if "z" in df.columns:
        samp = df.sample(min(len(df), 2000))
        # choose y axis (bonus_success > success > zeros)
        if "bonus_success" in samp.columns and samp["bonus_success"].notna().any():
            yvals = samp["bonus_success"]
        elif "success" in samp.columns and samp["success"].notna().any():
            yvals = samp["success"]
        else:
            yvals = pd.Series(np.zeros(len(samp)))
        alt_scatter.add_trace(go.Scattergl(x=samp["z"], y=yvals, mode="markers",
                                           marker=dict(size=4, opacity=0.6)))
        alt_scatter.update_layout(title="Altitude vs success/bonus_success", xaxis_title="z (m)", yaxis_title="success")
        alt_hist.add_trace(go.Histogram(x=df["z"], nbinsx=40))
        alt_hist.update_layout(title="Altitude distribution", xaxis_title="z (m)", yaxis_title="count")
    else:
        alt_scatter.update_layout(title="No altitude data (z missing)")
        alt_hist.update_layout(title="No altitude data (z missing)")

    # 3D reward scatter & volume
    marker_surf = make_marker_surface()
    reward3d = go.Figure()
    reward_vol = go.Figure()
    if all(c in df.columns for c in ("x","y","z","reward")):
        df3 = df.dropna(subset=["x","y","z","reward"])
        if len(df3) > 5000:
            df3 = df3.sample(5000)
        reward3d.add_trace(go.Scatter3d(x=df3["x"], y=df3["y"], z=df3["z"], mode="markers",
                                       marker=dict(size=3, color=df3["reward"], colorscale="Viridis", colorbar=dict(title="Reward"))))
        reward3d.add_trace(marker_surf)
        reward3d.update_layout(title="3D Reward scatter", scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"), height=600)

        # Volume: sample to safe number
        dv = df3.copy()
        if len(dv) > 3000:
            dv = dv.sample(3000)
        # plotly's Volume expects x,y,z,value arrays
        reward_vol.add_trace(go.Volume(x=dv["x"], y=dv["y"], z=dv["z"], value=dv["reward"],
                                      opacity=0.12, surface_count=12, colorscale="Viridis"))
        reward_vol.add_trace(marker_surf)
        reward_vol.update_layout(title="3D Reward volume (sampled)", scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"), height=650)
    else:
        reward3d.update_layout(title="3D Reward scatter: missing columns (x,y,z,reward)")
        reward_vol.update_layout(title="3D Reward volume: missing columns")

    # trajectory & tube
    traj_fig = go.Figure()
    tube_fig = go.Figure()
    if all(c in df.columns for c in ("x","y","z","reward","time")):
        dft = df.dropna(subset=["x","y","z","reward","time"]).sort_values("time")
        if len(dft) > 5000:
            dft = dft.iloc[::max(1, len(dft)//5000)]
        # line
        traj_fig.add_trace(go.Scatter3d(x=dft["x"], y=dft["y"], z=dft["z"], mode="lines",
                                       line=dict(width=6, color=dft["reward"], colorscale="Viridis", colorbar=dict(title="Reward"))))
        traj_fig.add_trace(marker_surf)
        traj_fig.update_layout(title="3D Trajectory (colored by reward)", scene=dict(xaxis_title="x",yaxis_title="y",zaxis_title="z"), height=900)
        # tube: build small circles around each point (sample)
        dt = dft.iloc[::max(1, int(len(dft)//400))]  # limit to ~400 points
        rmin, rmax = dt["reward"].min(), dt["reward"].max()
        denom = (rmax - rmin) + 1e-9
        radii = 0.05 + (dt["reward"] - rmin) / denom * 0.4
        angles = np.linspace(0, 2*np.pi, 18)
        xs, ys, zs, cols = [], [], [], []
        for (x0,y0,z0,radius,val) in zip(dt["x"], dt["y"], dt["z"], radii, dt["reward"]):
            for a in angles:
                xs.append(x0 + radius * math.cos(a))
                ys.append(y0 + radius * math.sin(a))
                zs.append(z0)
                cols.append(val)
        tube_fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="markers",
                                       marker=dict(size=2, color=cols, colorscale="Viridis", opacity=0.6)))
        tube_fig.add_trace(marker_surf)
        tube_fig.update_layout(title="Reward Tube (sampled)", scene=dict(xaxis_title="x",yaxis_title="y",zaxis_title="z"), height=900)
    else:
        traj_fig.update_layout(title="Trajectory: missing columns (x,y,z,reward,time)")
        tube_fig.update_layout(title="Tube: missing columns")

    # recent episodes aggregation
    recent = []
    if "episode" in df_raw.columns:
        agg = {"steps":("step","max")}
        if "bonus_success" in df_raw.columns:
            agg["bonus_success"]=("bonus_success","max")
        elif "success" in df_raw.columns:
            agg["bonus_success"]=("success","max")
        if "stage" in df_raw.columns:
            agg["stage"]=("stage","max")
        if "termination_reason" in df_raw.columns:
            agg["termination"]=("termination_reason","last")
        ep = df_raw.groupby("episode").agg(**agg).reset_index().sort_values("episode",ascending=False).head(50)
        recent = ep.to_dict("records")

    # camera preview
    cam_src = ""
    try:
        if camp.exists():
            with open(camp,"rb") as f:
                b = f.read()
                cam_src = "data:image/png;base64," + base64.b64encode(b).decode("ascii")
    except Exception as e:
        print("[dashboard] camera load error:", e)

    # debug text (important!)
    debug_text = (
        f"Loaded rows: {len(df_raw)}\n"
        f"Filtered rows (window): {len(df)}\n"
        f"Binned rows: {len(df_binned)}\n"
        f"reward_arr finite: {np.isfinite(reward_arr).sum()}\n"
        f"success_arr finite: {np.isfinite(success_arr).sum()}\n"
        f"px_arr finite: {np.isfinite(px_arr).sum()}\n"
        f"x range: {df['x'].min() if 'x' in df.columns else 'n/a'} .. {df['x'].max() if 'x' in df.columns else 'n/a'}\n"
        f"y range: {df['y'].min() if 'y' in df.columns else 'n/a'} .. {df['y'].max() if 'y' in df.columns else 'n/a'}\n"
        f"z range: {df['z'].min() if 'z' in df.columns else 'n/a'} .. {df['z'].max() if 'z' in df.columns else 'n/a'}\n"
        f"Columns: {list(df_raw.columns)}\n"
        f"CSV path: {csvp}\n"
    )

    return (reward_fig, success_fig, px_fig, alt_scatter, alt_hist, reward3d, reward_vol, traj_fig, tube_fig, recent, cam_src, debug_text)


# ----------------------- RUN -----------------------
if __name__ == "__main__":
    print("Dashboard starting. Default CSV:", CSV_PATH)
    app.run(debug=False, port=8050)
