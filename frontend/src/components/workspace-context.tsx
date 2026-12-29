"use client";

import * as React from "react";
import {
  fetchWorkspaces,
  type WorkspaceId,
  type WorkspaceItem,
} from "@/lib/api";

interface WorkspaceContextValue {
  hasExpanded: boolean;
  workspace: WorkspaceId;
  setWorkspace: (ws: WorkspaceId) => void;
  workspaces: WorkspaceItem[];
  supportedExtensions: string[];
  loading: boolean;
  error: string | null;
  refreshWorkspaces: () => Promise<void>;
}

const WorkspaceContext = React.createContext<WorkspaceContextValue | undefined>(
  undefined
);

const STORAGE_KEY = "deepshield_active_workspace";

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [hasExpanded, setHasExpanded] = React.useState(false);
  const [workspace, setWorkspaceState] = React.useState<WorkspaceId>("expanded");
  const [workspaces, setWorkspaces] = React.useState<WorkspaceItem[]>([]);
  const [supportedExtensions, setSupportedExtensions] = React.useState<string[]>([
    "mp4",
    "avi",
    "mov",
    "mkv",
    "webm",
  ]);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);

  const load = React.useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchWorkspaces();
      setHasExpanded(Boolean(data.has_expanded));
      setWorkspaces(data.workspaces);
      if (data.supported_extensions?.length) {
        setSupportedExtensions(data.supported_extensions);
      }

      let stored: string | null = null;
      try {
        stored = window.localStorage.getItem(STORAGE_KEY);
      } catch {
        stored = null;
      }

      if (stored === "expanded" && data.has_expanded) {
        setWorkspaceState("expanded");
      } else if (stored === "baseline") {
        setWorkspaceState("baseline");
      } else {
        setWorkspaceState(data.default_workspace);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to DeepShield AI backend API."
      );
      setHasExpanded(false);
      setWorkspaceState("baseline");
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    void load();
  }, [load]);

  const setWorkspace = React.useCallback(
    (ws: WorkspaceId) => {
      if (ws === "expanded" && !hasExpanded) return;
      setWorkspaceState(ws);
      try {
        window.localStorage.setItem(STORAGE_KEY, ws);
      } catch {
        // Ignore storage restrictions
      }
    },
    [hasExpanded]
  );

  return (
    <WorkspaceContext.Provider
      value={{
        hasExpanded,
        workspace,
        setWorkspace,
        workspaces,
        supportedExtensions,
        loading,
        error,
        refreshWorkspaces: load,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace(): WorkspaceContextValue {
  const ctx = React.useContext(WorkspaceContext);
  if (!ctx) {
    throw new Error("useWorkspace must be used within WorkspaceProvider");
  }
  return ctx;
}
