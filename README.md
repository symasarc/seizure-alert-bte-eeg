# Seizure Alert System with Behind-the-Ear EEG

CMP764 Next Generation IoT Applications, Fall 2026, Group 1: Emre Özçatal, Şeyma Sarcan (Hacettepe University).

A behind-the-ear (bte) EEG patch detects seizures on the device every second. A gateway on the patient's phone delivers alarms to caregivers' phones over the home network, without internet. A cloud service stores incidents, personalizes each patient's alarm threshold from caregiver labels, and lets a doctor follow every patient.

- **Final report:** *link to be added*
- **Demo video:** *link to be added*

## Repository layout

| Folder | What it contains |
|---|---|
| `seizure_iot/src/seizure_iot/` | Python package: signal processing, features, patch model, evaluation, and the IoT system (`system/`: patch, gateway, cloud, MQTT messages and access rules) |
| `seizure_iot/scripts/` | Data download, feature extraction, system runners (patch, gateway, demo, closed loop), phone bundle, measurement scripts, figure generation |
| `seizure_iot/experiments/` | Experiments behind the report results; `archive/` holds earlier explored alternatives |
| `seizure_iot/artifacts/` | Trained patch models (`.joblib`) |
| `seizure_iot/results/measure/` | System measurement results (latency, disconnect, outage, bandwidth, closed loop, phone, offline test) |
| `seizure_iot/broker/` | Mosquitto configuration, example users and the script that generates passwords and access rules |
| `seizure_iot/configs/default.yaml` | Signal, window, feature, model and path settings |
| `seizure_iot/tests/` | Python tests |
| `app/` | Caregiver Android app and doctor web app (Expo / React Native, TypeScript), see `app/README.md` |
| `docs/` | Cloud API (`API.md`), report source (`final_report.tex`, `progress_report.tex`) and figures |

## Requirements

- Python 3.10 or newer
- Mosquitto 2.x (MQTT broker), with `mosquitto_passwd` on the PATH
- Node.js 22.13 or newer and npm (only for the app; React Native 0.88 requires it)
- For the phone gateway: an Android phone with Termux (from GitHub or F-Droid)
- About 70 GB of disk space for the SeizeIT2 EEG data (only needed to reproduce the experiments or to replay recordings)

## Setup

### 1. Python package

```bash
cd seizure_iot
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt     # pinned versions we used
pip install -e . --no-deps
pytest -q                           # runs without the dataset; real-data tests: pytest -m slow
```

`requirements.txt` covers the package, the IoT system, the data download and the tests. Some archived experiments and E12 need extra packages that are not pinned: `pip install shap torch xgboost catboost`.

### 2. Dataset

We use **SeizeIT2** (OpenNeuro, dataset `ds005873`, CC0): 125 patients, behind-the-ear EEG, about 11,600 hours and 883 seizures. Download it in BIDS layout into `data/seizeit2/` at the repository root, for example with the AWS CLI:

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds005873 data/seizeit2
```

The data folder can be moved with the environment variable `SA_DATA` (it must contain `seizeit2/`). The official split is used: `sub-001` to `sub-096` for training and `sub-097` to `sub-125` for validation. Movement data (experiment E14 only) is downloaded with `python scripts/download_mov.py [val|train|all]`.

The system can be tried without the full dataset: the quick demo below needs only the recordings of one validation patient (for example `sub-122`).

### 3. Broker users and access rules

```bash
cd seizure_iot/broker
cp users.example users.local        # then change every password
python make_auth.py                 # writes passwd and acl (both ignored by git)
mosquitto -c mosquitto.conf         # MQTT on 1883, WebSocket on 9001
```

Each line of `users.local` is `name password [patient ids]`. Patches, the gateway and caregivers can only use their own patient's topics.

### 4. Cloud tokens

The cloud reads its tokens from the environment variable `SA_TOKENS`, a JSON map `token -> [role, patient or "*"]` (roles: `gateway`, `doctor`, `caregiver`). For the phone bundle, copy `broker/cloud_tokens.example` to `broker/cloud_tokens.local` and enter the same gateway token there.

## Reproducing the experiments

Run from `seizure_iot/`. Each experiment writes its tables to `results/`.

```bash
python scripts/build_features.py --jobs 4       # EEG feature cache (needed by all experiments)
python scripts/build_features_ecg.py            # ECG features (E4 to E6 only)
python scripts/build_features_mov.py            # movement features (E14 only)
```

| Result in the report | Command |
|---|---|
| Validation result, 29 patients: 74.0% sensitivity at 9.2 false alarms per hour | `python experiments/e6_tune.py` |
| 5-fold cross-validation, 125 patients, 39 features: 83.0% at 9.5 false alarms per hour | `python experiments/e11_cv.py` |
| Same with 6 features (final, deployed model): 82.8% at 9.6 false alarms per hour | `python experiments/e11_cv.py --name 6f --bases ch1_logpow_theta,ch1_rel_theta,ch0_logpow_theta,ch0_logpow_alpha,ch1_logpow_gamma,ch1_rms` |
| SHAP ranking and pruning from 39 to 6 features | `python experiments/e12_shap.py` |
| Pre-processing variants | `python experiments/e13_build.py`, then `python experiments/e13_compare.py` |
| Movement data (E14): motion-veto pre-check | `python experiments/e14_mov_precheck.py` |
| Movement data (E14): 6 features + movement features, e.g. EEG-module motion | `python experiments/e11_cv.py --name mov_eeg --no-artifact --bases <6 features above> --extra features_mov:eeg_` (other variants: `features_mov:chest_`, `features_mov:eeg_,chest_`, `--extra-ctx raw,ema10`) |
| Explored alternatives (models, context, ECG, personalization) | `experiments/e1_patch.py` to `e5_final.py` (also shared code for the experiments above) and `experiments/archive/` |

Models in `artifacts/`: `patch_final.joblib` is the deployed 6-feature model loaded by the patch (`patch_final_6f.joblib` is the same model under the name written by `e11_cv.py --name 6f`). `patch_trainonly*.joblib` are trained by `scripts/train_trainonly.py` on the 96 training patients only, so the live-system measurements never use a model that has seen the validation patients. The other files are variants written by `e11_cv.py --name <tag>`.

### System measurements

Results are in `results/measure/`.

```bash
python scripts/measure_latency.py      # per-hop alarm latency
python scripts/measure_disconnect.py   # time until "device lost"
python scripts/measure_outage.py       # internet outage, message delivery
python scripts/measure_bandwidth.py    # bytes per hour versus raw EEG streaming
python scripts/measure_loop.py         # closed loop on the 29 validation patients
python scripts/make_slide_figures.py --report   # report figures into docs/figures/
```

The test without internet between the PC and a real phone is `scripts/offline_test.ps1` (Windows PowerShell): `.\scripts\offline_test.ps1 -PhoneIp <phone IP> -PcPrefix <first octets of the PC's IP>`. Each script prints its options with `--help`.

## Running the system

The patch is simulated on a PC: it replays a SeizeIT2 recording through the deployed model in real time and publishes over MQTT. Everything else runs as it would in a home.

### Quick demo on one PC

With Mosquitto running (Setup step 3):

```bash
python scripts/run_demo.py --pid demo --subject sub-122 --run 30
```

This starts the patch, the gateway and a console caregiver that prints incidents.

### Full system

1. **Cloud** (FastAPI, SQLite), from `seizure_iot/`:
   ```bash
   export SA_TOKENS='{"<gateway token>": ["gateway", "*"], "<doctor token>": ["doctor", "*"]}'
   export SA_CLOUD_DB=results/cloud/cloud.db
   uvicorn seizure_iot.system.cloud:app --host 0.0.0.0 --port 8000
   ```
   The cloud also serves the doctor web app from `app/dist` (build it with `cd app && npm run export:web`). To reach it from the internet we used an ngrok tunnel with a fixed address: `ngrok http --url=<your ngrok domain> 8000`. The API is described in `docs/API.md`.

2. **Gateway**, either on the PC:
   ```bash
   SA_GATEWAY_TOKEN=<gateway token> python scripts/run_gateway.py --pid demo --cloud http://<cloud address>:8000
   ```
   or on an Android phone (Termux):
   ```bash
   # PC: builds dist/phone_gateway.zip (gateway token from broker/cloud_tokens.local); copy it to the phone
   python scripts/make_phone_bundle.py --cloud-url https://<your ngrok domain>
   # in Termux:
   pkg install python mosquitto unzip && pip install paho-mqtt websockets
   unzip phone_gateway.zip -d ~/phone_gateway && cd ~/phone_gateway
   bash start_cloud.sh demo                     # gateway with cloud forwarding; bash start.sh demo runs it without the cloud
   bash stop.sh                                 # to stop
   ```
   On Android, keep Termux awake (notification: *Acquire wakelock*) and exclude it from battery optimization.

3. **Patch** (PC, replaying a recording with a seizure; the first alarm comes about 30 s after the start):
   ```bash
   python scripts/run_patch.py --pid demo --subject sub-122 --run 30 --speed 1 --start 840 --duration 240 --host <gateway IP> --port 1883
   ```

4. **Caregiver app** (Android): install the APK (see below), choose *Caregiver*, then in the settings enter the broker address `ws://<gateway IP>:9001` (`ws://127.0.0.1:9001` if the app runs on the gateway phone), the caregiver's username and password from `users.local`, and the patient ID. *Order* decides whether this phone rings immediately (caregiver 1) or only when an alarm is forwarded after 60 s (caregiver 2).

5. **Doctor web app**: open the cloud address in a browser (or run `cd app && npm run web` locally), choose *Doctor*, and enter the cloud address and the doctor token.

## App

```bash
cd app
npm install
npm run web            # doctor web app in the browser
npm run typecheck
npx eas-cli build -p android --profile preview    # caregiver APK (needs an Expo account)
```

The caregiver features that run in the background (foreground service, full-screen alarm over the lock screen, alarm volume) use a native module in `app/modules/seizure-alarm/`, so they work only in the APK, not in Expo Go. More details are in `app/README.md`.

## Credentials

No real passwords or tokens are stored in this repository. `users.local`, `passwd`, `acl`, `cloud_tokens.local` and databases are ignored by git; `users.example` and `cloud_tokens.example` show their format. The demo tokens built into the cloud (`doctor-secret`, `gateway-secret`) are used only when `SA_TOKENS` is not set and must not be used outside a local test.

## Data, software and acknowledgements

- **Dataset:** M. Bhagubai *et al.*, "SeizeIT2: Wearable dataset of patients with focal epilepsy," *Scientific Data*, vol. 12, p. 1228, 2025, doi: 10.1038/s41597-025-05580-x. OpenNeuro `ds005873` (CC0).
- **Evaluation:** event-based scoring follows the SeizeIT2 baseline and SzCORE (J. Dan *et al.*, *Epilepsia*, 2025).
- **Main software:** LightGBM, scikit-learn, NumPy, SciPy, pandas, pyEDFlib, Eclipse Mosquitto, Eclipse Paho MQTT, FastAPI, Uvicorn, Expo / React Native, MQTT.js, ngrok.
- **AI tools:** AI assistants were used for coding assistance and language editing; all code and results were checked by the authors. Details are in the report.

## License

MIT, see `LICENSE`.
