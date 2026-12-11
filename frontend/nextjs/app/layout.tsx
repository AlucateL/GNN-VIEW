import type { Metadata } from "next";
import { Nunito } from "next/font/google";
import "./globals.css";
import { buildCssVars } from '../src/lib/colors';

const nunito = Nunito({
  variable: "--font-nunito",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "GNN-VIEW",
  description: "Interactive GNN graph visualizer for AI weather model exploration",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head><style dangerouslySetInnerHTML={{ __html: buildCssVars() }} /></head>
      {/* Browser extensions (e.g. Grammarly) add attributes to <body> before React hydrates.
          suppressHydrationWarning ignores attribute differences on this element only. */}
      <body className={`${nunito.variable} antialiased`} suppressHydrationWarning>
        {children}
      </body>
    </html>
  );
}
