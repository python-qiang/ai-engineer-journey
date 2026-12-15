import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "Codebase Intelligence",
  description: "Evidence-backed answers about a code base",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
