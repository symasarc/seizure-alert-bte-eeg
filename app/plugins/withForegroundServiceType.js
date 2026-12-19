const { withAndroidManifest, AndroidConfig } = require("expo/config-plugins");

const SERVICE = "com.asterinet.react.bgactions.RNBackgroundActionsTask";
const SUBTYPE = "Keeps a persistent MQTT connection open to receive seizure alarms from the caregiver's home broker";

module.exports = function withForegroundServiceType(config) {
  return withAndroidManifest(config, (cfg) => {
    const manifest = cfg.modResults.manifest;
    manifest.$["xmlns:tools"] = manifest.$["xmlns:tools"] ?? "http://schemas.android.com/tools";
    const app = AndroidConfig.Manifest.getMainApplicationOrThrow(cfg.modResults);
    app.service = (app.service ?? []).filter((s) => s.$["android:name"] !== SERVICE);
    app.service.push({
      $: {
        "android:name": SERVICE,
        "android:foregroundServiceType": "specialUse",
        "android:exported": "false",
        "tools:node": "merge",
      },
      property: [
        {
          $: {
            "android:name": "android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE",
            "android:value": SUBTYPE,
          },
        },
      ],
    });
    return cfg;
  });
};
