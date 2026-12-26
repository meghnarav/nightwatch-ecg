import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // The browser demo is plain files under /<repository name> on GitHub Pages.
  ...(process.env.NEXT_PUBLIC_BROWSER_DEMO === "1" && {
    output: "export" as const,
    basePath: process.env.NEXT_PUBLIC_BASE_PATH || "",
  }),
};

export default nextConfig;
