"use client";

import * as React from "react";
import { useWorkspace } from "@/components/workspace-context";
import {
  analyzeVideoFile,
  type AnalyzeResponse,
  type WorkspaceId,
} from "@/lib/api";

interface AnalysisContextValue {
  selectedFile: File | null;
  previewUrl: string | null;
  uploadError: string | null;
  computeGradcam: boolean;
  setComputeGradcam: (val: boolean) => void;
  computeWindows: boolean;
  setComputeWindows: (val: boolean) => void;
  openAccordions: string[];
  setOpenAccordions: (val: string[]) => void;
  analyzing: boolean;
  analysisError: string | null;
  analysisResponse: AnalyzeResponse | null;
  selectFile: (file: File) => void;
  clearVideo: () => void;
  runAnalysis: (workspace: WorkspaceId) => Promise<void>;
}

const AnalysisContext = React.createContext<AnalysisContextValue | undefined>(
  undefined
);

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const { supportedExtensions } = useWorkspace();

  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const previewUrlRef = React.useRef<string | null>(null);

  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [computeGradcam, setComputeGradcam] = React.useState(true);
  const [computeWindows, setComputeWindows] = React.useState(true);
  const [openAccordions, setOpenAccordions] = React.useState<string[]>([]);

  const [analyzing, setAnalyzing] = React.useState(false);
  const [analysisError, setAnalysisError] = React.useState<string | null>(null);
  const [analysisResponse, setAnalysisResponse] =
    React.useState<AnalyzeResponse | null>(null);

  const revokeCurrentUrl = React.useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
  }, []);

  React.useEffect(() => {
    return () => {
      revokeCurrentUrl();
    };
  }, [revokeCurrentUrl]);

  const selectFile = React.useCallback(
    (file: File) => {
      const ext = file.name.split(".").pop()?.toLowerCase() || "";
      if (!supportedExtensions.includes(ext)) {
        setUploadError(
          `Unsupported file extension ".${ext}". Please select one of: ${supportedExtensions.join(", ")}.`
        );
        return;
      }
      revokeCurrentUrl();
      const nextUrl = URL.createObjectURL(file);
      previewUrlRef.current = nextUrl;

      setUploadError(null);
      setAnalysisError(null);
      setAnalysisResponse(null);
      setOpenAccordions([]);
      setSelectedFile(file);
      setPreviewUrl(nextUrl);
    },
    [supportedExtensions, revokeCurrentUrl]
  );

  const clearVideo = React.useCallback(() => {
    revokeCurrentUrl();
    setSelectedFile(null);
    setPreviewUrl(null);
    setUploadError(null);
    setAnalysisError(null);
    setAnalysisResponse(null);
    setOpenAccordions([]);
  }, [revokeCurrentUrl]);

  const runAnalysis = React.useCallback(
    async (workspace: WorkspaceId) => {
      if (!selectedFile || analyzing) return;
      setAnalyzing(true);
      setAnalysisError(null);
      try {
        const resp = await analyzeVideoFile({
          file: selectedFile,
          workspace,
          computeGradcam,
          computeWindows,
        });
        setAnalysisResponse(resp);
      } catch (err) {
        setAnalysisError(
          err instanceof Error
            ? err.message
            : "Multimodal analysis failed unexpectedly."
        );
      } finally {
        setAnalyzing(false);
      }
    },
    [selectedFile, analyzing, computeGradcam, computeWindows]
  );

  return (
    <AnalysisContext.Provider
      value={{
        selectedFile,
        previewUrl,
        uploadError,
        computeGradcam,
        setComputeGradcam,
        computeWindows,
        setComputeWindows,
        openAccordions,
        setOpenAccordions,
        analyzing,
        analysisError,
        analysisResponse,
        selectFile,
        clearVideo,
        runAnalysis,
      }}
    >
      {children}
    </AnalysisContext.Provider>
  );
}

export function useAnalysis(): AnalysisContextValue {
  const ctx = React.useContext(AnalysisContext);
  if (!ctx) {
    throw new Error("useAnalysis must be used within AnalysisProvider");
  }
  return ctx;
}
