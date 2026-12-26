import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "nightwatch-ecg — Sleep Apnea Screening Dashboard",
  description:
    "Minute-by-minute sleep apnea screening on single-lead ECG recordings from PhysioNet Apnea-ECG (research prototype, not a diagnostic tool).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="bg-white text-slate-900">{children}</body>
    </html>
  );
}
