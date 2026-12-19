# Test without internet, run 1 (3 December 2026, 15:24–15:33)

Setup: phone (Honor 600) hotspot, mobile data off, home Wi-Fi off; Mosquitto, the WebSocket bridge and the gateway run in Termux on the phone. The PC is connected to the hotspot. Script: `scripts/offline_test.ps1`. Replay: sub-122 run 30, 840–1080 s, 1x.

## Results
- PC IP <pc-ip>, phone <phone-ip> (broker port 1883 reachable, found in 8 s).
- The internet was really unavailable: TCP 1.1.1.1:443 unreachable, DNS could not resolve example.com.
- Alarm 1 (t_dev 870, 15:29:20): `delivered: true`, so the path patch → broker on the phone worked without internet.
- Alarm 2 (988, 15:31:18) and alarm 3 (1034, 15:32:04): `delivered: false` + `local_alarm`. The PC had been moved back to the home Wi-Fi, so the broker could not be reached and the patch fell back to its local alarm (an unplanned disconnect test; expected behaviour).

## Failed part
- Expo did not start: the script called `npx expo start --lan --offline`, which gives `CommandError: Specify at most one of: --offline, --host, --tunnel, --lan, --localhost`. The caregiver app could not be loaded on the phone, so this run does NOT show that the alarm reached the caregiver app without internet.
- Fix: `--offline` alone (REACT_NATIVE_PACKAGER_HOSTNAME gives the LAN IP). Tried on the home network: Metro reported "packager-status:running" after about 1 min.

## Next
- Run 2: same setup; about 1 min after the PC joins the hotspot, open exp://<pc-ip>:8081 in Expo Go.
