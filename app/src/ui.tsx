import { ReactNode, useState } from "react";
import { Platform, Pressable, StatusBar, StyleProp, StyleSheet, Text, TextInput, TextInputProps, View, ViewStyle } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { C } from "./theme";

export function useTopInset() {
  const top = useSafeAreaInsets().top;
  return Math.max(top, Platform.OS === "android" ? (StatusBar.currentHeight ?? 0) : 0);
}

export function Button({
  title,
  onPress,
  secondary,
  disabled,
  style,
}: {
  title: string;
  onPress: () => void;
  secondary?: boolean;
  disabled?: boolean;
  style?: StyleProp<ViewStyle>;
}) {
  return (
    <Pressable onPress={onPress} disabled={disabled} style={[s.btn, secondary && s.btn2, disabled && { opacity: 0.5 }, style]}>
      <Text style={[s.btnText, secondary && s.btn2Text]}>{title}</Text>
    </Pressable>
  );
}

export function Field({ label, revealable, ...p }: TextInputProps & { label: string; revealable?: boolean }) {
  const [shown, setShown] = useState(false);
  const input = (
    <TextInput
      style={[s.input, revealable && { paddingRight: 64 }]}
      placeholderTextColor="#8A8D96"
      autoCapitalize="none"
      autoCorrect={false}
      {...p}
      secureTextEntry={revealable ? !shown : p.secureTextEntry}
    />
  );
  return (
    <View style={{ marginBottom: 12 }}>
      <Text style={s.label}>{label}</Text>
      {revealable ? (
        <View>
          {input}
          <Pressable
            onPress={() => setShown((v) => !v)}
            hitSlop={8}
            accessibilityRole="button"
            accessibilityLabel={shown ? "Hide password" : "Show password"}
            style={{ position: "absolute", right: 0, top: 0, bottom: 0, paddingHorizontal: 12, justifyContent: "center" }}
          >
            <Text style={{ color: C.muted, fontSize: 14 }}>{shown ? "Hide" : "Show"}</Text>
          </Pressable>
        </View>
      ) : (
        input
      )}
    </View>
  );
}

export const Screen = ({ children }: { children: ReactNode }) => <View style={s.screen}>{children}</View>;

export const Card = ({ children, style }: { children: ReactNode; style?: StyleProp<ViewStyle> }) => (
  <View style={[s.card, style]}>{children}</View>
);

export function Chip({
  text,
  selected,
  onPress,
  color,
}: {
  text: string;
  selected?: boolean;
  onPress?: () => void;
  color?: string;
}) {
  const col = color ?? C.accent;
  return (
    <Pressable
      onPress={onPress}
      disabled={!onPress}
      style={[s.chip, { borderColor: selected ? col : C.border, backgroundColor: selected ? col : C.card }]}
    >
      <Text style={{ color: selected ? "#fff" : col, fontWeight: "600" }}>{text}</Text>
    </Pressable>
  );
}

const PILL_BG: Record<string, string> = {
  [C.ok]: C.okBg,
  [C.warn]: C.warnBg,
  [C.danger]: C.dangerBg,
  [C.alarm]: C.dangerBg,
};

export function Pill({ text, color, onPress }: { text: string; color: string; onPress?: () => void }) {
  return (
    <Pressable onPress={onPress} disabled={!onPress} style={[s.pill, { backgroundColor: PILL_BG[color] ?? C.tint }]}>
      <Text style={{ color, fontSize: 13, fontWeight: "600" }}>{text}</Text>
    </Pressable>
  );
}

export const labelColor = (label?: string | null) =>
  label === "true" ? C.ok : label === "false" ? C.warn : label === "missed" ? C.danger : C.accent;

export const Muted = ({ children }: { children: ReactNode }) => (
  <Text style={{ color: C.muted, fontSize: 14 }}>{children}</Text>
);

const s = StyleSheet.create({
  screen: { flex: 1, padding: 20, backgroundColor: C.bg, gap: 12 },
  btn: { backgroundColor: C.accent, paddingHorizontal: 16, minHeight: 48, borderRadius: 14, alignItems: "center", justifyContent: "center" },
  btn2: { backgroundColor: C.card, borderWidth: 1, borderColor: C.border },
  btnText: { color: "#fff", fontSize: 17, fontWeight: "600" },
  btn2Text: { color: C.accent },
  label: { fontSize: 13, color: C.muted, marginBottom: 4 },
  input: { borderWidth: 1, borderColor: C.border, backgroundColor: C.card, borderRadius: 12, padding: 10, minHeight: 44, fontSize: 16, color: C.ink },
  card: { backgroundColor: C.card, borderWidth: 1, borderColor: C.border, borderRadius: 14, padding: 16, gap: 6 },
  pill: { alignSelf: "flex-start", borderRadius: 14, paddingHorizontal: 10, paddingVertical: 3 },
  chip: { minHeight: 44, paddingHorizontal: 14, borderRadius: 22, borderWidth: 1, alignItems: "center", justifyContent: "center" },
});
