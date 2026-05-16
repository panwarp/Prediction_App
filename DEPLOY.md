# Deploying the Stick-slip Severity Predictor

Two equally easy options.  Both are **free** and give you a public URL you can
encode into the QR code.

| option | URL pattern | best for |
|---|---|---|
| **Streamlit Community Cloud** | `https://<repo>.streamlit.app/` | first-time deployers — one click |
| **Hugging Face Spaces**       | `https://huggingface.co/spaces/<user>/<name>` | longer-running apps, more RAM |

---

## Option A — Streamlit Cloud  (VS Code workflow)

### 1.  Open the folder in VS Code
- `File → Open Folder…` → choose **`Prediction_App`**.
- You should see in the left panel:
  ```
  app.py
  requirements.txt
  runtime.txt
  README.md
  DEPLOY.md
  generate_qr.py
  StickSlip_QR.png
  model/et.joblib
  poster/StickSlip_Poster.pdf
  .gitignore
  .streamlit/config.toml
  ```

### 2.  Sanity check locally  (optional but recommended — 30 sec)
Open VS Code's integrated terminal  (`Ctrl + ` `` ` `` ` on Windows, `Cmd + ` `` ` `` ` on Mac)
and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

VS Code pops a notification "Your app is running on port 8501 — open in browser".
Click it and confirm the sliders work and predictions show.  Stop the server
with `Ctrl + C` in the terminal.

### 3.  Put the folder in a GitHub repo

There are two equally good ways.

**3a — VS Code Source Control panel (point-and-click)**
1. Click the *Source Control* icon in the activity bar (the branch icon, 3rd
   from top).
2. Click **Initialize Repository**.
3. Type a commit message ("first commit") and click **Commit**.  Approve
   "Stage everything" when prompted.
4. Click **Publish Branch** → choose **Publish to GitHub public**.  VS Code
   creates the repo for you in one step (you may need to sign in to GitHub).

**3b — Terminal commands (equivalent)**
```bash
git init
git add .
git commit -m "first commit"
git branch -M main
gh repo create stick-slip-predictor --public --source=. --remote=origin --push
# or, without the GitHub CLI:
# git remote add origin https://github.com/<your-user>/stick-slip-predictor.git
# git push -u origin main
```

### 4.  Deploy on Streamlit Cloud  (~ 1 minute)
1. Go to <https://share.streamlit.io> and sign in with the same GitHub account.
2. Click **New app**.
3. Fill in:
   - Repository: `<your-user>/stick-slip-predictor`
   - Branch:     `main`
   - Main file:  `app.py`
4. Click **Deploy**.  Streamlit installs the deps from `requirements.txt`,
   loads the model from `model/et.joblib`, and gives you a URL like
   `https://stick-slip-predictor-<hash>.streamlit.app/`.

### 5.  Regenerate the QR code with the real URL
Back in VS Code terminal:

```bash
python generate_qr.py "https://stick-slip-predictor-<hash>.streamlit.app/"
```

That overwrites `StickSlip_QR.png` with a QR that points to your live app.
Drop it into the poster's QR slot and you're done.

---

## Option B — Hugging Face Spaces

1. Create an account at <https://huggingface.co> if you haven't already.
2. Click **New → Space → Streamlit**.  Give it a name (eg. `stick-slip`).
3. In the *Files* tab, **drag-and-drop** the following into the Space:
   - `app.py`
   - `requirements.txt`
   - `model/et.joblib`            (keep the `model/` subfolder)
   - `poster/StickSlip_Poster.pdf` (keep the `poster/` subfolder)
   - `.streamlit/config.toml`
4. Space auto-builds and runs.  The URL is
   `https://huggingface.co/spaces/<user>/stick-slip`.
5. Regenerate the QR with that URL the same way:
   `python generate_qr.py "https://huggingface.co/spaces/<user>/stick-slip"`.

---

## File-size notes

- `model/et.joblib` is ~27 MB — well under GitHub's 100 MB per-file limit and
  Streamlit Cloud's 1 GB repo limit, so no Git LFS needed.
- `poster/StickSlip_Poster.pdf` is ~9 MB — same; no special handling needed.

## Troubleshooting

| symptom | fix |
|---|---|
| Streamlit Cloud build fails on `joblib.load` | confirm `runtime.txt` says `python-3.11` and `scikit-learn>=1.3` is in `requirements.txt` |
| Sliders / number-inputs reset on each click | normal — Streamlit reruns the whole script every interaction; values come from widget state |
| "App is over the resource limits" | trim `n_estimators` of the Extra Trees model and re-pickle |
| Slow first load (~10 s) | one-time model load; cached with `@st.cache_resource` for subsequent visitors |
