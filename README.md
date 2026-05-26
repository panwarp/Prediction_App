# Stick-slip severity predictor — Streamlit web app

A live front-end for the trained Extra Trees model from *"Experimental and
Modeling Analysis of Stick–Slip Friction in Reciprocating Hydraulic Rod–Seal
Interfaces"* (Dr. Pawan Panwar, P. Michael, O. Mohammed, S. Daler — MSOE Fluid Power
Institute, 2026).

Visitors scan the QR on the poster and either:

1. Enter a single fluid / surface / operating condition and read the predicted
   stick-slip severity, **or**
2. Pick one variable, sweep it across a range, and see how severity changes.

A button at the bottom of the sidebar downloads the poster PDF.

## Quick local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>.

## Deploy on Streamlit Community Cloud  (free)

1. Create a public GitHub repository and push these 4 items:
   - `app.py`
   - `model/et.joblib`
   - `poster/StickSlip_Poster.pdf`
   - `requirements.txt`
2. Go to <https://share.streamlit.io>, click **New app**, point it at the repo
   and the `app.py` file, and click **Deploy**.
3. Streamlit gives you a public URL like
   `https://<user>-stick-slip.streamlit.app/`.  Copy that into the QR generator
   (or use the helper `generate_qr.py` here) and re-print.

## Deploy on Hugging Face Spaces (free)

1. Create a new **Streamlit** Space at <https://huggingface.co/spaces>.
2. Upload the same four files.
3. The Space publishes at `https://huggingface.co/spaces/<user>/<space>`.

Both options run on shared infrastructure — first load takes ~10 s while the
model loads, then predictions are instant.

## How the inputs become the model's 10 features

The model expects 10 engineered tribology features (`position_mm`,
`stroke_dir`, `U`, `Ra_uin`, `U_x_alpha`, `UoverP`, `logP_x_VI`, `API`,
`lambda_ratio`, `VI`).  The app computes the engineered ones on the fly so
visitors only see physical inputs they recognise:

- **Operating** — temperature (°C), pressure (bar), speed (mm/s)
- **Stroke** — position along stroke (mm), direction (extend/retract)
- **Surface** — rod roughness Ra (µin)
- **Fluid** — viscosity @ 40 °C and 100 °C, density, viscosity index, API,
  pressure-viscosity α.  Fluid A/B/C/D presets are provided.

Walther's equation gives the temperature-resolved viscosity, and a Hamrock-
Dowson central-film calculation gives `lambda_ratio` from speed, pressure,
viscosity, α and the entered roughness.

## Severity classes (used in the colored badge)

| SS (lb)        | class                            | meaning                       |
| -------------- | -------------------------------- | ----------------------------- |
| < 1.0          | Low (well-lubricated)            | hydrodynamic regime           |
| 1.0 – 3.0      | Moderate                         | onset of mixed lubrication    |
| 3.0 – 8.0      | High                             | boundary lubrication likely   |
| > 8.0          | Severe (boundary stick-slip)     | erratic motion / seal damage  |

These thresholds come from the boxplot in the *Effect of Lubrication Regime*
panel of the poster.
