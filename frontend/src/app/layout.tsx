import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { Providers } from "@/components/providers";
import { Navbar } from "@/components/navbar";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "DeepShieldAI — Multimodal Environmental Audio-Visual Verification",
  description:
    "Multimodal deepfake detection for AI-generated environmental audio and video trained on VCapAV.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f8fafc" },
    { media: "(prefers-color-scheme: dark)", color: "#0b0d10" },
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${jetbrainsMono.variable}`}
    >
      <body
        suppressHydrationWarning
        className="relative min-h-dvh bg-background font-sans text-foreground flex flex-col overflow-x-hidden"
      >
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 -z-10 overflow-hidden"
        >
          <div className="absolute -top-40 left-1/2 h-[420px] w-[780px] -translate-x-1/2 rounded-full bg-cyan-500/[0.06] blur-3xl dark:bg-cyan-400/[0.07]" />
          <div className="forensic-grid absolute inset-0 opacity-[0.35] dark:opacity-[0.22]" />
        </div>
        <Providers>
          <Navbar />
          <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">
            {children}
          </main>
          <footer className="border-t py-5 text-center text-xs text-muted-foreground">
            <div className="mx-auto max-w-6xl px-4 sm:px-6">
              DeepShieldAI &middot; Multimodal Environmental Audio-Visual Deepfake Detection (VCapAV Research Prototype)
            </div>
          </footer>
        </Providers>
      </body>
    </html>
  );
}
