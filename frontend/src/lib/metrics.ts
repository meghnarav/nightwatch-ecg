export function formatMinuteOffset(minuteIndex: number): string {
  const hrs = Math.floor(minuteIndex / 60);
  const mins = minuteIndex % 60;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}`;
}
