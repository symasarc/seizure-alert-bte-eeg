import { ReactNode } from "react";
import { Pressable, RefreshControl, ScrollView, StyleSheet, Text, useWindowDimensions, View } from "react-native";
import { Card } from "./ui";
export { Pill } from "./ui";
import { C } from "./theme";

export function Page({ children, onRefresh, loading }: { children: ReactNode; onRefresh?: () => void; loading?: boolean }) {
  return (
    <ScrollView
      style={{ flex: 1, backgroundColor: C.bg }}
      contentContainerStyle={s.page}
      refreshControl={onRefresh ? <RefreshControl refreshing={!!loading} onRefresh={onRefresh} /> : undefined}
    >
      <View style={s.inner}>{children}</View>
    </ScrollView>
  );
}

export const H1 = ({ children }: { children: ReactNode }) => (
  <Text style={{ fontSize: 26, fontWeight: "700", color: C.ink }}>{children}</Text>
);

export const H2 = ({ children }: { children: ReactNode }) => (
  <Text style={{ fontSize: 18, fontWeight: "600", color: C.ink }}>{children}</Text>
);

export function Stat({ label, value, hint, color = C.accent }: { label: string; value: string; hint?: string; color?: string }) {
  return (
    <Card style={{ flexGrow: 1, flexBasis: 150, minWidth: 140, overflow: "hidden", paddingTop: 19 }}>
      <View style={{ position: "absolute", top: 0, left: 0, right: 0, height: 3, backgroundColor: color }} />
      <Text style={{ color: C.muted, fontSize: 13 }}>{label}</Text>
      <Text style={{ color, fontSize: 36, fontWeight: "700" }}>{value}</Text>
      {hint ? <Text style={{ color: C.muted, fontSize: 12 }}>{hint}</Text> : null}
    </Card>
  );
}

export function Segmented<T extends string>({ options, value, onChange }: { options: { key: T; label: string }[]; value: T; onChange: (k: T) => void }) {
  return (
    <View style={s.seg}>
      {options.map((o) => (
        <Pressable key={o.key} onPress={() => onChange(o.key)} style={[s.segItem, o.key === value && { backgroundColor: C.accent }]}>
          <Text style={{ color: o.key === value ? "#fff" : C.accent, fontSize: 14, fontWeight: "600" }}>{o.label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export const ErrorBox = ({ text }: { text: string }) => (
  <View style={{ backgroundColor: C.dangerBg, borderColor: C.danger, borderWidth: 1, borderRadius: 12, padding: 12 }}>
    <Text style={{ color: C.danger, fontSize: 15 }}>{text}</Text>
  </View>
);

export interface Col<T> {
  title: string;
  width: number;
  render: (row: T) => ReactNode;
}

export function Table<T>({ cols, rows, keyOf, empty }: { cols: Col<T>[]; rows: T[]; keyOf: (r: T) => string; empty: string }) {
  const { width } = useWindowDimensions();
  if (width < 600) {
    if (rows.length === 0) {
      return (
        <View style={s.box}>
          <Text style={{ padding: 14, color: C.muted }}>{empty}</Text>
        </View>
      );
    }
    const [first, ...rest] = cols;
    return (
      <View style={{ gap: 8 }}>
        {rows.map((r) => (
          <View key={keyOf(r)} style={s.card}>
            {first ? <View>{first.render(r)}</View> : null}
            <View style={s.items}>
              {rest.map((c) => (
                <View key={c.title} style={s.item}>
                  <Text style={s.itemTitle}>{c.title}</Text>
                  {c.render(r)}
                </View>
              ))}
            </View>
          </View>
        ))}
      </View>
    );
  }
  return (
    <View style={s.box}>
      <ScrollView horizontal showsHorizontalScrollIndicator contentContainerStyle={{ flexGrow: 1 }}>
        <View style={{ flexGrow: 1, minWidth: cols.reduce((a, c) => a + c.width, 0) }}>
          <View style={[s.row, { backgroundColor: C.tint }]}>
            {cols.map((c) => (
              <Text key={c.title} style={[s.cell, s.head, { flexGrow: 1, flexBasis: c.width, minWidth: c.width }]}>
                {c.title}
              </Text>
            ))}
          </View>
          {rows.length === 0 ? (
            <Text style={{ padding: 14, color: C.muted }}>{empty}</Text>
          ) : (
            rows.map((r) => (
              <Pressable
                key={keyOf(r)}
                style={(st) => [s.row, { borderTopWidth: 1, borderTopColor: C.border }, (st as { hovered?: boolean }).hovered && { backgroundColor: C.tint }]}
              >
                {cols.map((c) => (
                  <View key={c.title} style={[s.cell, { flexGrow: 1, flexBasis: c.width, minWidth: c.width }]}>
                    {c.render(r)}
                  </View>
                ))}
              </Pressable>
            ))
          )}
        </View>
      </ScrollView>
    </View>
  );
}

export const Cell = ({ children, bold, color }: { children: ReactNode; bold?: boolean; color?: string }) => (
  <Text style={{ color: color ?? C.ink, fontSize: 15, fontWeight: bold ? "600" : "400" }}>{children}</Text>
);

const s = StyleSheet.create({
  page: { padding: 20, alignItems: "center" },
  inner: { width: "100%", maxWidth: 1200, gap: 16 },
  box: { backgroundColor: C.card, borderWidth: 1, borderColor: C.border, borderRadius: 14, overflow: "hidden" },
  card: { backgroundColor: C.card, borderWidth: 1, borderColor: C.border, borderRadius: 12, padding: 12, gap: 8 },
  seg: { flexDirection: "row", alignSelf: "flex-start", borderWidth: 1, borderColor: C.border, borderRadius: 12, overflow: "hidden", backgroundColor: C.card },
  segItem: { paddingHorizontal: 16, minHeight: 40, justifyContent: "center" },
  items: { flexDirection: "row", flexWrap: "wrap", columnGap: 16, rowGap: 8 },
  item: { minWidth: 100, gap: 2 },
  itemTitle: { color: C.muted, fontSize: 12 },
  row: { flexDirection: "row", alignItems: "center" },
  cell: { paddingHorizontal: 14, paddingVertical: 12, justifyContent: "center" },
  head: { color: C.muted, fontSize: 13, fontWeight: "600" },
});
