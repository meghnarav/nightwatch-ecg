import type { Metadata } from "next";
import "@fontsource-variable/source-sans-3";
import "./globals.css";

export const metadata: Metadata = {
  title: "Finding sleep apnea in a single heartbeat recording | Nightwatch ECG",
  authors: [{ name: "Meghna Ravikumar" }],
  description:
    "A plain-language report on detecting sleep apnea from one overnight ECG, with the working model. Research prototype, not for clinical use.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
