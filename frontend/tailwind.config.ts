import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        emeraldBrand: {
          DEFAULT: "#2eb398",
          dark: "#23917b",
          light: "#e8f7f4",
        },
      },
    },
  },
  plugins: [],
};

export default config;
