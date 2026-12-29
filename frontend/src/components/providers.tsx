"use client";

import * as React from "react";
import { MotionConfig } from "framer-motion";
import { ThemeProvider as NextThemesProvider } from "next-themes";
import { AnalysisProvider } from "@/components/analysis-context";
import { WorkspaceProvider } from "@/components/workspace-context";

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <NextThemesProvider
      attribute="class"
      defaultTheme="dark"
      enableSystem={false}
      disableTransitionOnChange
    >
      <MotionConfig reducedMotion="user">
        <WorkspaceProvider>
          <AnalysisProvider>{children}</AnalysisProvider>
        </WorkspaceProvider>
      </MotionConfig>
    </NextThemesProvider>
  );
}
