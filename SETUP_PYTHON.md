# Setting up Python to run the simulation (Windows)

For the person who will run the code. Follow the steps in order.
Replace `D:\thesis` with the project folder (the folder that contains `main.py`).

---

## 1. Python version

| | Version |
|---|---|
| Required | Python **3.12 or 3.13** |
| Tested | Python 3.13 |
| Not recommended | 3.14 (not tested) and 3.11 or older (the packages below do not install) |

Check the installed version in Command Prompt (cmd):

```
python --version
```

If it prints 3.12.x or 3.13.x, go to step 3. Otherwise do step 2.

---

## 2. Install or update Python

1. Open https://www.python.org/downloads/windows/ and download the **Windows installer (64-bit)** for Python 3.13 (or 3.12).
2. Run the installer.
3. On the first screen **tick "Add python.exe to PATH"**, then click **Install Now**.
4. Close cmd, open a new cmd, and check again:

```
python --version
```

Notes:
- Updating means installing the newer version next to the old one. Do not uninstall the old one unless it is no longer needed.
- If `python` still shows the wrong version, use the launcher with the version number: `py -3.13 --version`. Then use `py -3.13` instead of `python` in the commands below.
- If `'python' is not recognized`, Python is not on the PATH. Run the installer again and tick "Add python.exe to PATH".

---

## 3. Create a virtual environment

A virtual environment keeps this project's packages separate from everything else on the computer. Create it once per computer.

```
cd /d D:\thesis
python -m venv venv
```

Start (activate) it. Do this every time a new cmd window is opened:

```
venv\Scripts\activate
```

The prompt now starts with `(venv)`. To leave it later: `deactivate`.

If activation is blocked in PowerShell, use cmd instead of PowerShell.

---

## 4. Packages needed

Pinned versions (the same list is in `requirements.txt`):

| Package | Version |
|---|---|
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| econml | 0.17.0 |
| joblib | 1.6.0 |
| matplotlib | 3.11.2 |
| openpyxl | 3.1.5 |

Use exactly these versions on every computer, so that all computers give the same results.

---

## 5. Install and update the packages

With the virtual environment active (`(venv)` visible) and `requirements.txt` in the project folder:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the install. It should print `0.17.0 1.9.1 2.5.3`:

```
python -c "import econml, sklearn, numpy; print(econml.__version__, sklearn.__version__, numpy.__version__)"
```

Useful commands:

```
pip list                          # show installed packages
pip install -r requirements.txt   # run again to fix a missing or wrong version
pip install numpy==2.5.3          # install one package at a specific version
```

Do **not** run `pip install --upgrade` on the packages. Newer versions can change the results. If a package must change, change it in `requirements.txt` on every computer.

---

## 6. Stop the computer sleeping during a long run

```
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
```

Keep the power plugged in and pause Windows updates.

---

## 7. Run the code

1. Open `main.py` in Notepad:

```
notepad main.py
```

2. Test first: set `RUN_MODE = "pilot"`, leave **one** scenario line uncommented in `SCENARIO_SELECTION`, save, then run:

```
python main.py
```

It must finish without errors.

3. Real run: set `RUN_MODE = "all"`. These lines must be **identical on every computer**:

```
STRUCTURES = ["independent", "correlated"]
SETTINGS = ["S1", "S2", "S3", "S4"]
SAMPLE_SIZES = [500, 2500, 5000]
N_REPLICATIONS = 200
BASE_SEED = 42
```

Only the scenario line (the one without `#`) differs between computers. Then:

```
python main.py
```

Leave the window open until it finishes. Results are saved under `results\main_experiments\<scenario folder>`.

---

## 8. Common problems

| Message | What to do |
|---|---|
| `'python' is not recognized` | Python is not on the PATH. Reinstall and tick "Add python.exe to PATH". |
| `No module named ...` | The virtual environment is not active. Run `venv\Scripts\activate`, then try again. |
| `Could not find a version that satisfies the requirement ...` | Wrong Python version (for example 3.11). Install 3.12 or 3.13 and recreate `venv`. |
| `UserWarning: ... penalty ...` | Only a warning. The run continues. It comes from an old file in the project, so replace old files with the latest ones. |
| The run stops or the computer restarts | Delete that scenario's folder under `results\main_experiments\` and start it again. |

If something else goes wrong, send the last lines of the error message to the researcher.
