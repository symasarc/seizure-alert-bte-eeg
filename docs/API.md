# Cloud API (for app developers)

Base address: `http://<host>:8000`. Every request needs the header `X-Token: <token>`. Invalid token: 401; role or patient not allowed: 403.
Roles: `doctor` (all patients), `caregiver` (own patient only), `gateway` (phone tier; not used by the app).
Demo tokens (only when `SA_TOKENS` is not set): doctor `doctor-secret`; caregiver tokens are rows of the `caregivers` table (token -> pid).

## Login
There is no separate login endpoint: the token is the identity. The app takes the token at login and finds the role as follows:
- `GET /patients` returns 200 for a doctor and 403 for a caregiver; 401 means an invalid token.
- A caregiver's patient ID (`pid`) is given together with the token during setup.

## Endpoints

| Method | Path | Role | Description |
|---|---|---|---|
| GET | `/patients` | doctor | Patient list with lock state |
| GET | `/patients/{pid}/incidents?limit=100` | doctor, caregiver | Incidents (newest first) with label |
| GET | `/patients/{pid}/feedback` | doctor, caregiver | Caregiver labels |
| GET | `/patients/{pid}/config` | doctor, caregiver | Current threshold, version, lock |
| PUT | `/patients/{pid}/config` | doctor | Set the threshold manually (also works while locked) |
| POST | `/patients/{pid}/lock` | doctor | Lock the threshold |
| POST | `/patients/{pid}/unlock` | doctor | Unlock the threshold |
| GET | `/patients/{pid}/thresholds` | doctor | Threshold and lock history |

Sending labels: the caregiver app does not send labels to the cloud directly but to the phone tier (MQTT `patient/{pid}/feedback`); the phone tier forwards them to the cloud with `POST /ingest`. `/ingest` is for the `gateway` role only.

### GET /patients
```json
[{"pid": "p1", "incidents": 12, "seizure_incidents": 9, "last": 1767225600.5, "locked": false}]
```

### GET /patients/{pid}/incidents
```json
[{"id": "a1b2c3d4e5f6", "type": "seizure", "state": "acked", "start_ts": 1767225000.0,
  "last_ts": 1767225060.0, "n_alarms": 3, "level": 0, "label": "true"}]
```
`type`: seizure | device_lost | device_back. `state`: open | acked | escalated | closed. `label`: true | false | missed | null.

### GET /patients/{pid}/feedback
```json
[{"id": "f1", "incident_id": "a1b2c3d4e5f6", "label": "false", "event_t_dev": 0.0, "by": "anne", "ts": 1767225100.0}]
```

### GET /patients/{pid}/config
```json
{"pid": "p1", "threshold": 0.62, "version": 3, "reason": "feedback", "ts": 1767225200.0, "locked": false}
```
If there is no threshold yet: `{"pid": "p1", "threshold": null, "version": 0, "locked": false}`.

### PUT /patients/{pid}/config  (doctor)
```json
{"threshold": 0.7, "reason": "doctor", "lock": true}
```
`lock` is optional: `true` locks the threshold, `false` unlocks it, and if it is missing the lock state does not change.
Response: `{"version": 4, "locked": true}` (current lock state). The phone tier checks the config every 30 s and sends a new version to the patch on `patient/{pid}/config`.

### POST /patients/{pid}/lock  and  /unlock  (doctor)
Optional request body: `{"reason": "calibration done"}`. Response: `{"locked": true}` / `{"locked": false}`.
While locked, caregiver labels and summaries are stored, but the threshold does not change automatically.

### GET /patients/{pid}/thresholds  (doctor)
Oldest first; `reason`: `feedback` (automatic), `doctor` (manual), `lock`/`unlock`, or the reason written by the doctor.
```json
[{"ts": 1767225200.0, "version": 3, "threshold": 0.62, "reason": "feedback", "locked": 0},
 {"ts": 1767225300.0, "version": 3, "threshold": 0.62, "reason": "calibration done", "locked": 1}]
```

## CORS
Allowed origins for browser calls (Expo web) are set with the environment variable `SA_CORS_ORIGINS` (comma-separated). Default: `http://localhost` and `http://127.0.0.1` on ports 8081, 19006, 3000, 5173. The doctor web app served by the cloud itself (from `app/dist`) needs no CORS setting.
