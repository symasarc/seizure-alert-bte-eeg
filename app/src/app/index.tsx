import { Redirect, router } from "expo-router";
import { Platform, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { C } from "../theme";
import { useTopInset } from "../ui";

const WEB = Platform.OS === "web";
const WEB_DISABLED_DESC = "The caregiver app is available on phones only";

const ROLES = [
  { title: "Caregiver", desc: "Receive, acknowledge and label alarms", href: "/caregiver" },
  { title: "Doctor", desc: "Monitor patients and manage thresholds", href: "/doctor" },
] as const;

export default function RoleSelect() {
  if (WEB) return <Redirect href="/doctor" />;
  const top = useTopInset();
  return (
    <ScrollView style={s.root} contentContainerStyle={[s.content, { paddingTop: top + 20 }]}>
      <View style={s.column}>
        <Text style={s.name}>Seizure Alarm</Text>
        <Text style={s.subtitle}>Seizure alert system using behind-the-ear EEG</Text>
        <Text style={s.label}>Select your role</Text>
        <View style={s.list}>
          {ROLES.map((r) => {
            const off = WEB && r.href === "/caregiver";
            return (
              <Pressable
                key={r.href}
                disabled={off}
                accessibilityState={off ? { disabled: true } : undefined}
                onPress={() => router.push(r.href)}
                style={({ pressed, hovered }: { pressed: boolean; hovered?: boolean }) => [
                  s.card,
                  off && s.cardOff,
                  !off && hovered && s.cardHover,
                  !off && pressed && s.cardPressed,
                ]}
              >
                <View style={[s.bar, off && s.barOff]} />
                <View style={s.text}>
                  <Text style={s.title}>{r.title}</Text>
                  <Text style={s.desc}>{off ? WEB_DISABLED_DESC : r.desc}</Text>
                </View>
                {!off && <Text style={s.chevron}>›</Text>}
              </Pressable>
            );
          })}
        </View>
      </View>
    </ScrollView>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  content: { flexGrow: 1, justifyContent: "center", alignItems: "center", paddingHorizontal: 20, paddingBottom: 20 },
  column: { width: "100%", maxWidth: 440 },
  name: { fontSize: 28, fontWeight: "700", color: C.ink },
  subtitle: { fontSize: 15, color: C.muted, marginTop: 4, marginBottom: 32 },
  label: { fontSize: 13, fontWeight: "600", color: C.muted, marginBottom: 10 },
  list: { gap: 12 },
  card: {
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: C.card,
    borderWidth: 1,
    borderColor: C.border,
    borderRadius: 14,
    paddingVertical: 16,
    paddingRight: 16,
    paddingLeft: 14,
    gap: 14,
  },
  cardHover: { borderColor: C.accent },
  cardPressed: { backgroundColor: C.bg, borderColor: C.accent },
  cardOff: { opacity: 0.55 },
  barOff: { backgroundColor: C.muted },
  bar: { width: 4, alignSelf: "stretch", borderRadius: 2, backgroundColor: C.accent },
  text: { flex: 1, gap: 2 },
  title: { fontSize: 18, fontWeight: "600", color: C.ink },
  desc: { fontSize: 14, color: C.muted },
  chevron: { fontSize: 28, color: C.muted, lineHeight: 30 },
});
