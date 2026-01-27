import type { NextConfig } from "next";

// Static export: `next build` writes plain HTML/CSS/JS to web/out, which FastAPI serves
// at / in production. In development the app calls the API at NEXT_PUBLIC_API_BASE.
const config: NextConfig = {
  output: "export",
  reactStrictMode: true,
  images: { unoptimized: true },
};

export default config;
