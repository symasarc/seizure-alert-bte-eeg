import { Stack, router, usePathname } from "expo-router";
import { useEffect } from "react";
import { Pressable, Text, View } from "react-native";
import { DoctorProvider, useDoctor } from "../../doctor";
import { C } from "../../theme";
import { useTopInset } from "../../ui";

function Header() {
  const { conn, logout } = useDoctor();
  const top = useTopInset();
  return (
    <View style={{ flexDirection: "row", alignItems: "center", paddingHorizontal: 20, paddingTop: top + 12, paddingBottom: 12, backgroundColor: C.card, borderBottomWidth: 1, borderBottomColor: C.border, gap: 16 }}>
      <Pressable onPress={() => router.replace("/doctor")} style={{ flex: 1 }}>
        <Text style={{ fontSize: 17, fontWeight: "700", color: C.ink }}>Seizure Alarm · Doctor</Text>
      </Pressable>
      <Pressable onPress={() => router.push("/doctor/settings")}>
        <Text style={{ color: C.accent, fontSize: 15, fontWeight: "600" }}>Settings</Text>
      </Pressable>
      {conn && (
        <Pressable onPress={() => logout().then(() => router.replace("/doctor/settings"))}>
          <Text style={{ color: C.accent, fontSize: 15, fontWeight: "600" }}>Log out</Text>
        </Pressable>
      )}
    </View>
  );
}

function Guard() {
  const { ready, conn } = useDoctor();
  const path = usePathname();
  useEffect(() => {
    if (ready && !conn && path !== "/doctor/settings") router.replace("/doctor/settings");
  }, [ready, conn, path]);
  if (!ready) return null;
  return (
    <View style={{ flex: 1, backgroundColor: C.bg }}>
      <Header />
      <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: C.bg } }} />
    </View>
  );
}

export default function DoctorLayout() {
  return (
    <DoctorProvider>
      <Guard />
    </DoctorProvider>
  );
}
