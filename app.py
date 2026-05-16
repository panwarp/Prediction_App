"""
Stick-slip severity prediction — Streamlit web app
==================================================
Front-end for the trained Extra Trees model from
"Experimental and Modeling Analysis of Stick–Slip Friction in Reciprocating
Hydraulic Rod–Seal Interfaces" — O. Mohammed, Dr. Pawan Panwar, P. Michael
(MSOE Fluid Power Institute, 2026).

Single-point mode: enter fluid + surface + operating conditions → SS prediction.
Range-sweep mode: vary one variable; shows mean SS, 10-90 percentile uncertainty
band (from per-tree predictions), and shaded boundary / mixed / EHL regimes.
"""
from pathlib import Path
import io, joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Stick-slip severity predictor",
                   page_icon="🛢️", layout="wide")
st.title("Stick-slip severity predictor")
st.caption("Predict reciprocating rod-seal stick-slip severity for *your* "
           "hydraulic fluid, surface and operating conditions. Model: trained "
           "Extra Trees regressor (test R² = 0.91).  \n"
           "**Milwaukee School of Engineering** · *Dr. Pawan Panwar  ·  Paul Michael*  \n"
           "📧 panwarp@msoe.edu  ·  michael@msoe.edu")

# ------------- physics helpers -------------
PSI2BAR = 0.0689476
RPRIME = 1.0 / (1.0/0.0254 + 1.0/0.0254)
EPRIME = 2.0 / ((1.0-0.30**2)/210e9 + (1.0-0.49**2)/70e9)
def walther_nu(T_C, kv40, kv100):
    T_K, T40, T100 = T_C+273.15, 313.15, 373.15
    a40, a100 = np.log10(np.log10(kv40+0.7)), np.log10(np.log10(kv100+0.7))
    m = (a40-a100)/(np.log10(T100)-np.log10(T40))
    b = a40 + m*np.log10(T40)
    return 10**(10**(b - m*np.log10(T_K))) - 0.7
def fluid_props(T_C, kv40, kv100, sg):
    nu = walther_nu(T_C, kv40, kv100)
    rho = sg + (60.0 - (T_C*9/5+32))*4e-4
    return nu, rho, nu*rho
def hd_film(eta_cP, U_mms, P_bar, Ra_uin, a_GPa):
    Ra_rod = Ra_uin*2.54e-8; a = a_GPa*1e-9
    eta0, U = eta_cP/1000.0, U_mms/1000.0
    Pmax = 3.0*max(P_bar, 5.0)*1e5
    hc = 1.55*(a**0.53)*((U*eta0)**0.67)*(EPRIME**0.061)*(RPRIME**0.33)*(Pmax**-0.201)
    return hc, hc/max(Ra_rod, 1e-12)

FEATURE_COLS = ['position_mm','stroke_dir','U','Ra_uin','U_x_alpha',
                'UoverP','logP_x_VI','API','lambda_ratio','VI']
def make_features(position_mm, stroke_dir, U_mms, Ra_uin,
                  P_bar, T_C, VI, API, kv40, kv100, sg, alpha):
    _, _, eta = fluid_props(T_C, kv40, kv100, sg)
    _, lam = hd_film(eta, U_mms, P_bar, Ra_uin, alpha)
    Pe = max(P_bar, 5.0)
    return {'position_mm':position_mm,'stroke_dir':int(stroke_dir),
            'U':U_mms,'Ra_uin':Ra_uin,'U_x_alpha':U_mms*alpha,
            'UoverP':U_mms/Pe,'logP_x_VI':np.log10(Pe)*VI,
            'API':API,'lambda_ratio':lam,'VI':VI}

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent/'model'/'et.joblib')
model = load_model()

def predict_mean(rows):
    X = pd.DataFrame(rows)[FEATURE_COLS].values
    return model.predict(X)
def predict_with_uncertainty(rows, qlow=10, qhigh=90):
    """Return (mean, q_low, q_high) using per-tree predictions."""
    X = pd.DataFrame(rows)[FEATURE_COLS].values
    tree_preds = np.stack([t.predict(X) for t in model.estimators_], axis=0)
    return tree_preds.mean(0), np.percentile(tree_preds, qlow, axis=0), \
           np.percentile(tree_preds, qhigh, axis=0)

def regime(lam):
    return "Boundary" if lam<1 else ("Mixed" if lam<3 else "EHL")
def sev_class(SS):
    if SS<1: return "Low (well-lubricated)","🟢"
    if SS<3: return "Moderate","🟡"
    if SS<8: return "High","🟠"
    return "Severe (boundary stick-slip)","🔴"

PRESETS = {
    "Custom": None,
    "Fluid A — Group II baseline":      dict(kv40=40.14, kv100=6.537, sg=0.8566, VI=115, API=33.7, alpha=16.6),
    "Fluid B — Group I high-viscosity": dict(kv40=57.62, kv100=9.050, sg=0.8786, VI=136, API=29.6, alpha=17.9),
    "Fluid C — Group I baseline":       dict(kv40=40.94, kv100=6.503, sg=0.8716, VI=110, API=30.8, alpha=17.0),
    "Fluid D — Group V high-VI":        dict(kv40=34.20, kv100=12.76, sg=0.8586, VI=389, API=33.3, alpha=16.6),
}

with st.sidebar:
    st.header("Fluid")
    preset = st.selectbox("Preset / custom fluid", list(PRESETS.keys()), index=1)
    p = PRESETS[preset] or dict(kv40=40.0, kv100=6.5, sg=0.86, VI=120, API=32.0, alpha=17.0)
    kv40  = st.number_input("Viscosity @ 40 °C  (mm²/s)", 10.0, 120.0, float(p['kv40']),  0.5)
    kv100 = st.number_input("Viscosity @ 100 °C (mm²/s)",  4.0,  30.0, float(p['kv100']),0.1)
    sg    = st.number_input("Density @ 15.6 °C (g/cc)",   0.78,  0.95, float(p['sg']),   0.001)
    VI    = st.number_input("Viscosity index (-)",         80.0, 450.0,float(p['VI']),    1.0)
    API   = st.number_input("API gravity",                 15.0,  45.0,float(p['API']),   0.1)
    alpha = st.number_input("Pressure-viscosity α (1/GPa)", 5.0,  25.0,float(p['alpha']), 0.1)
    st.divider()
    with open(Path(__file__).parent/'poster'/'StickSlip_Poster.pdf','rb') as f:
        st.download_button("📥 Download poster (PDF)", data=f,
                           file_name="StickSlip_Poster.pdf", use_container_width=True)

tab_single, tab_sweep = st.tabs(["Single point", "Range sweep"])

# ============== Single point ==============
with tab_single:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Operating conditions")
        T = st.selectbox("Temperature  (°C)", [50, 70], index=0)
        P_bar = st.slider("Pressure  (bar)", 5, 200, 100, 5)
        U     = st.slider("Speed  (mm/s)",   2, 100,  20, 1)
    with c2:
        st.subheader("Stroke geometry")
        position_mm = st.slider("Position along stroke  (mm)", 0, 250, 50, 5)
        stroke_dir = st.radio("Stroke direction",
                              ["Extend (+1)","Retract (−1)"], horizontal=True)
        dir_val = 1 if stroke_dir.startswith("Extend") else -1
    with c3:
        st.subheader("Rod surface")
        Ra_uin = st.slider("Roughness Ra  (µin)", 1.40, 4.0, 3.0, 0.05)

    row = make_features(position_mm, dir_val, U, Ra_uin, P_bar, T,
                        VI, API, kv40, kv100, sg, alpha)
    yhat  = predict_mean([row])
    SS    = float(np.expm1(yhat[0]))
    label, icon = sev_class(SS)
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted  log(1 + SS)", f"{yhat[0]:.3f}")
    m2.metric("Stick-slip severity  SS (lb)", f"{SS:.2f}")
    m3.metric("λ  (film / roughness)", f"{row['lambda_ratio']:.2f}", regime(row['lambda_ratio']))
    m4.metric("Severity class", label, icon)
    with st.expander("See the 10 features fed to the model"):
        st.dataframe(pd.DataFrame([row])[FEATURE_COLS].T.rename(columns={0:'value'}))

# ============== Range sweep ==============
with tab_sweep:
    st.markdown("Pick **one** variable to sweep across a range while the others "
                "stay fixed.  The plot shows predicted severity along the sweep "
                "with shaded lubrication regimes (boundary / mixed / EHL) "
                "computed from the resulting λ.")
    cA, cB = st.columns([1, 2])
    with cA:
        var = st.selectbox("Variable to sweep",
                           ["Speed (mm/s)","Pressure (bar)","Position (mm)",
                            "Roughness Ra (µin)","Viscosity index VI",
                            "Pressure-viscosity α (1/GPa)"])
        steps = st.slider("Grid points", 10, 80, 40, 5)
        st.markdown("**Fixed conditions**")
        T_fix   = st.selectbox("Temperature  (°C)", [50, 70], index=0, key='Tf')
        P_fix   = st.slider("Pressure  (bar)",   5, 200, 100, 5, key='Pf')
        U_fix   = st.slider("Speed  (mm/s)",     2, 100,  20, 1, key='Uf')
        pos_fix = st.slider("Position  (mm)",    0, 250,  50, 5, key='posf')
        Ra_fix  = st.slider("Ra  (µin)",       1.4, 4.0, 3.0, 0.05, key='Raf')
        dir_fix = st.radio("Stroke direction",
                           ["Extend (+1)","Retract (−1)"], horizontal=True, key='df')
        dvalf   = 1 if dir_fix.startswith("Extend") else -1
    with cB:
        if var == "Speed (mm/s)":           grid = np.linspace(2, 100,   steps); xlab=var
        elif var == "Pressure (bar)":       grid = np.linspace(5, 200,   steps); xlab=var
        elif var == "Position (mm)":        grid = np.linspace(0, 250,   steps); xlab=var
        elif var == "Roughness Ra (µin)":   grid = np.linspace(1.4, 4.0, steps); xlab=var
        elif var == "Viscosity index VI":   grid = np.linspace(80,  450, steps); xlab=var
        else:                               grid = np.linspace(5,   25,  steps); xlab=var

        rows = []
        for g in grid:
            args = dict(position_mm=pos_fix, stroke_dir=dvalf,
                        U_mms=U_fix, Ra_uin=Ra_fix, P_bar=P_fix, T_C=T_fix,
                        VI=VI, API=API, kv40=kv40, kv100=kv100, sg=sg, alpha=alpha)
            if   var=="Speed (mm/s)":           args['U_mms']       = float(g)
            elif var=="Pressure (bar)":         args['P_bar']       = float(g)
            elif var=="Position (mm)":          args['position_mm'] = float(g)
            elif var=="Roughness Ra (µin)":     args['Ra_uin']      = float(g)
            elif var=="Viscosity index VI":     args['VI']          = float(g)
            else:                               args['alpha']       = float(g)
            rows.append(make_features(**args))
        yhat = predict_mean(rows)
        SS   = np.expm1(yhat)
        lams  = np.array([r['lambda_ratio'] for r in rows])

        # ---- matplotlib chart with uncertainty band + regime shading ----
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        # regime shading driven by λ at each grid point
        boundary_band = lams < 1
        mixed_band    = (lams >= 1) & (lams < 3)
        ehl_band      = lams >= 3
        # paint contiguous regions
        def shade_band(mask, color, label):
            if not np.any(mask): return
            in_run = False; start = None
            for i, m in enumerate(mask):
                if m and not in_run: start = grid[i]; in_run = True
                elif not m and in_run:
                    ax.axvspan(start, grid[i], color=color, alpha=0.12, lw=0,
                               label=label); label = None; in_run = False
            if in_run:
                ax.axvspan(start, grid[-1], color=color, alpha=0.12, lw=0, label=label)
        shade_band(boundary_band, '#cc4444', 'Boundary  (λ<1)')
        shade_band(mixed_band,    '#e0b020', 'Mixed  (1≤λ<3)')
        shade_band(ehl_band,      '#3b8c4e', 'EHL  (λ≥3)')
        ax.plot(grid, SS, color='#1F3A6A', lw=2.4, label='Predicted SS')
        ax.set_xlabel(xlab); ax.set_ylabel('Stick-slip severity  SS  (lb)')
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper right', frameon=False, fontsize=10)
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)

        df = pd.DataFrame({xlab:grid,'log(1+SS)':yhat,'SS (lb)':SS,
                           'λ':lams,'regime':[regime(l) for l in lams]})
        st.download_button("Download sweep data (CSV)",
                           data=df.to_csv(index=False).encode(),
                           file_name="sweep.csv", use_container_width=True)
        with st.expander("View underlying numbers"):
            st.dataframe(df, use_container_width=True)

st.divider()
st.markdown(
    "**Model**: Extra Trees regressor, 200 trees, trained on 11 180 force-trace "
    "windows (4 fluids × 5 pressures × 2 temperatures × 7 speeds, 250 mm stroke). "
    "Test R² = 0.91, MAE = 0.09 in log(1+SS) space. _Disclaimer_ — predictions "
    "extrapolate the conditions tested in the underlying experiments; use within "
    "those ranges for the best confidence.\n\n"
    "—— Milwaukee School of Engineering ·  Dr. Pawan Panwar  ·  Paul Michael ——\n"
    "📧 panwarp@msoe.edu  ·  michael@msoe.edu"
)
