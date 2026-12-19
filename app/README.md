# Seizure Alert app (Expo + React Native, TypeScript)

One app, two roles.

- **Caregiver:** Android APK on a phone, MQTT over WebSocket to the home broker (no internet needed).
- **Doctor:** web app in a browser, cloud HTTP API only (no MQTT).

## Run

```
cd app
npm install
npm run web          # browser (doctor)
npm run export:web   # static build into dist/ (served by the cloud)
npm run typecheck
npx eas-cli build -p android --profile preview   # caregiver APK (needs an Expo account)
```

The caregiver's background features (foreground service, full-screen alarm over the lock screen, alarm volume) use the native module in `modules/seizure-alarm/`, so they work only in the APK, not in Expo Go.

## Caregiver settings

| Field | Example |
|---|---|
| Broker address | `ws://<gateway IP>:9001` (the phone or PC running Mosquitto, WebSocket listener from `seizure_iot/broker/mosquitto.conf`); `ws://127.0.0.1:9001` if the app runs on the gateway phone |
| Username | `caregiver-anne` (from `broker/users.local`) |
| Password | as in `users.local` |
| Patient ID | `p7` (several: `p7,p8`; must be in the user's access rules) |
| Order | Caregiver 1 rings immediately; caregiver 2 rings only when an alarm is forwarded after 60 s |

*Connection test* (under settings) shows the connection state and incoming alarm, incident, connection and heartbeat messages. *Background alarm setup* guides through the Android permissions needed for alarms while the phone is locked. Settings are stored with AsyncStorage (plain text on the device; localStorage on web).

Network note: the phone and the broker must be on the same network (home Wi-Fi or the gateway phone's hotspot). Use the broker host's LAN IP, not `localhost`, and allow port 9001 in the host firewall. Plain `ws://` only (no TLS); Android cleartext traffic is enabled in `app.json`.

## Caregiver UI

Tabs: *Now*, *History*, *Device*; settings from the header button. One shared MQTT connection (`src/store.tsx`) starts when the settings are complete. An open or escalated seizure incident not yet acknowledged by this device opens the full-screen alarm (`src/app/caregiver/alarm.tsx`); acknowledging leads to the label screen. Labels sent: `true`, `false`, `missed` (the cloud accepts no other values). History is kept in AsyncStorage; unsent labels are retried on reconnect (the label id is stable, so retries are idempotent).

## Doctor web app

Screens: patient list (alarms per hour, real / false / missed labels, threshold, status, last event), patient detail (threshold card with lock and manual set, threshold history, incidents), settings (cloud address and doctor token, saved in localStorage). The list refreshes every 10 s. A caregiver token is rejected with "This account is not a doctor account".

Values computed in the app (not provided by the API): alarms per hour = alarms of seizure incidents in the last 7 days / observed hours (at least 1 h, counted from the first incident); real / false / missed = label counts in the last 7 days.

## Code

- `src/messages.ts`: payload types and topic helpers, mirror of `seizure_iot/src/seizure_iot/system/messages.py`.
- `src/mqtt.ts`: caregiver MQTT client (mqtt.js, auto-reconnect, resubscribe, QoS 1 for alarm, incident and connection messages; acknowledgements and labels).
- `src/settings.ts`: persisted settings. `src/store.tsx`: shared caregiver state.
- `src/logic.ts`: pure caregiver state logic. `src/api.ts`, `src/doctor.tsx`, `src/doctorLogic.ts`: doctor API client, session and derived values.
- `src/app/`: expo-router screens (`index`, `caregiver/*`, `doctor/*`).
- `modules/seizure-alarm/`, `plugins/`: native Android alarm module and its config plugin.

## Tests

```
npm run test:logic    # caregiver state logic
npm run test:mqtt     # integration test against a temporary broker (env BROKER_WS, BROKER_TCP, MQTT_PW)
npm run test:doctor   # doctor API client against a local cloud (env CLOUD_URL, DOCTOR_TOKEN, CAREGIVER_TOKEN, CAREGIVER_PID, GATEWAY_TOKEN)
```

For `test:mqtt`, start a throwaway Mosquitto with its own passwd/acl on free ports; do not use the real broker. `test:doctor` asserts exact counts and changes p1's lock and threshold, so use a fresh database. A local cloud for it, from `seizure_iot/` (PowerShell):

```
$env:SA_CLOUD_DB="$env:TEMP\cloud-demo.db"
$env:SA_TOKENS='{"gateway-t":["gateway","*"],"doctor-t":["doctor","*"],"cg-t":["caregiver","p1"]}'
.venv\Scripts\python.exe -m uvicorn seizure_iot.system.cloud:app --port 8000
```
