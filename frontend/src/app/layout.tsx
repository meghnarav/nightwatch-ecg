import type { Metadata } from "next";
import "@fontsource-variable/atkinson-hyperlegible-next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Nightwatch: sleep apnea from an overnight ECG",
  description:
    "Finds the minutes of an overnight ECG that look like sleep apnea. Research prototype, not for clinical use.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
