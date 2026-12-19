# Test without internet, run 3, cloud check (3 December 2026, 16:02–16:14)

Setup as in run 2 (phone hotspot, mobile data and home Wi-Fi off; PC on the hotspot, cloud on the PC). Before the run, the "python.exe Block Private" rules in the Windows firewall were deleted and an allow rule "SeizureIoT Python (Private)" was added.

## Results
- No internet: TCP 1.1.1.1:443 and DNS failed.
- Patch: 3/3 alarms delivered, 0 local fallback ("1" in summary.txt is a counting error; patch.log says "0 local fallback").
- The cloud now receives data: 30 × POST /ingest. Incidents queued during the earlier runs were also delivered (the 15:29 and 15:41 incidents appeared on the doctor screen), which confirms the gateway's persistent outbox queue.
- Caregiver: alarm at 16:06, acknowledgement and "Real" label; a "seizure occurred but no alarm" report (for 15:38, entered at 16:08) appeared as "Missed" on the doctor screen.
- Doctor (phone, Expo Go, cloud <pc-ip>:8000): patient list, incidents and labels were shown; the threshold was set manually to 0.70 and locked (PUT config + POST lock, 16:13); the change is in the threshold history.
- The gateway polled the config from the cloud continuously (340 × GET /patients/demo/config, about every 2–3 s).

## Not verified
- Delivery of the new threshold to the patch: the replay had already ended (patch stopped), and the caregiver's Device tab showed "Threshold –". It had been verified on the home network on 2 December (doctor sets 0.70 + lock → gateway sends it to the patch in about 1 s).

## Note
- The config polling interval (about 2–3 s) was higher than needed. It was later increased to 30 s.
