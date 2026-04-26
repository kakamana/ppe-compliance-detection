import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "PPE Compliance Detection",
  description:
    "Multi-label PPE check (helmet / vest / gloves) on synthetic worker frames.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
