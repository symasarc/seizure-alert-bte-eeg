import { router } from "expo-router";
import { useEffect, useState } from "react";
import { View } from "react-native";
import { useDoctor } from "../../doctor";
import { ErrorBox, H1, Page } from "../../doctorUi";
import { Button, Card, Field, Muted } from "../../ui";

export default function DoctorSettings() {
  const { ready, conn, cloudUrl, login } = useDoctor();
  const [url, setUrl] = useState("");
  const [token, setToken] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (ready) {
      setUrl(cloudUrl);
      setToken(conn?.token ?? "");
    }
  }, [ready]);

  const submit = async () => {
    setBusy(true);
    setErr(null);
    const e = await login(url, token);
    setBusy(false);
    if (e) setErr(e);
    else router.replace("/doctor");
  };

  return (
    <Page>
      <View style={{ width: "100%", maxWidth: 520, alignSelf: "center", gap: 16 }}>
      <H1>Connection</H1>
      <Card style={{ gap: 4 }}>
        <Field label="Cloud address" value={url} keyboardType="url" placeholder="http://localhost:8000" onChangeText={setUrl} />
        <Field label="Doctor token" value={token} secureTextEntry onChangeText={setToken} onSubmitEditing={submit} />
        {err && <ErrorBox text={err} />}
        <Button title={busy ? "Connecting…" : "Log in"} onPress={submit} disabled={busy} style={{ marginTop: 8 }} />
        <Muted>The address and token are stored in this browser. Logging out deletes the token.</Muted>
      </Card>
      </View>
    </Page>
  );
}
