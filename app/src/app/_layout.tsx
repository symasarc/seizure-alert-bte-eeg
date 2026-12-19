import { Stack } from "expo-router";
import { C } from "../theme";

export default function Layout() {
  return (
    <Stack screenOptions={{ headerStyle: { backgroundColor: C.bg }, headerTintColor: C.ink, contentStyle: { backgroundColor: C.bg } }}>
      <Stack.Screen name="index" options={{ headerShown: false }} />
      <Stack.Screen name="caregiver" options={{ headerShown: false }} />
      <Stack.Screen name="doctor" options={{ headerShown: false }} />
    </Stack>
  );
}
