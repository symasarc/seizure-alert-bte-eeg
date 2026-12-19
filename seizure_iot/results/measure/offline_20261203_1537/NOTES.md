# Test without internet, run 2 (3 December 2026, 15:37–15:46)

- Setup: phone hotspot, mobile data and home Wi-Fi off; PC connected to the hotspot. Verified that the internet was unreachable (TCP 1.1.1.1:443 and DNS failed).
- Replay: sub-122 run 30, 840–1080 s, 1x.
- Result: 3/3 alarms reached the broker on the phone from the patch, 0 local fallback alarms (`patch.log`: "0 local fallback").
- Caregiver app (Expo Go, same phone): alarm at 15:41, acknowledgement and "real" label at 15:42, "device lost" at 15:45 after the patch stopped.
- "local fallback count 1" in `summary.txt` is a counting error; the correct value is 0, as in `patch.log`.
- The cloud received 0 ingests: the Windows firewall rule "python.exe Block Private" (Python310) blocked port 8000; it was removed after the test on 3 December. The alarm path does not use the cloud, so the result is not affected.
- Run 1 failed because of the Expo flag error in `offline_test.ps1` (fixed).
