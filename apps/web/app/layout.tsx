import type { Metadata } from "next";

import UserBar from "@/components/UserBar";

import "highlight.js/styles/github.css";

import "./globals.css";

export const metadata: Metadata = {
  title: "Codebase Intelligence",
  description: "Evidence-backed answers about a code base",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>
        <UserBar />
        {children}
      </body>
    </html>
  );
}
