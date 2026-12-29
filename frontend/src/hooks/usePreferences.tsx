/** Browser-only UI preferences persisted in localStorage (NEVER stores secrets or API keys!). */

import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { RetrievalStrategy } from "@/types/api";

export interface UiPreferences {
  sidebarCollapsed: boolean;
  defaultCollection: string;
  tableDensity: "compact" | "comfortable";
  defaultStrategy: RetrievalStrategy;
  defaultRrfK: number;
  defaultCandidateDepth: number;
  defaultTopK: number;
  defaultUseReranking: boolean;
  defaultTokenBudget: number;
}

const DEFAULT_PREFS: UiPreferences = {
  sidebarCollapsed: false,
  defaultCollection: "synthetic_demo_v2",
  tableDensity: "comfortable",
  defaultStrategy: "hybrid",
  defaultRrfK: 30,
  defaultCandidateDepth: 100,
  defaultTopK: 10,
  defaultUseReranking: false,
  defaultTokenBudget: 2048,
};

const STORAGE_KEY = "caretrace_ui_prefs_v1";

function loadPrefs(): UiPreferences {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<UiPreferences>;
    return { ...DEFAULT_PREFS, ...parsed };
  } catch {
    return DEFAULT_PREFS;
  }
}

interface PrefContextValue {
  prefs: UiPreferences;
  updatePrefs: (patch: Partial<UiPreferences>) => void;
  resetPrefs: () => void;
  activeCollection: string;
  setActiveCollection: (col: string) => void;
}

const PreferencesContext = createContext<PrefContextValue | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [prefs, setPrefs] = useState<UiPreferences>(loadPrefs);
  const [activeCollection, setActiveCollection] = useState<string>(() => loadPrefs().defaultCollection);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // ignore storage quota errors
    }
  }, [prefs]);

  const value = useMemo<PrefContextValue>(
    () => ({
      prefs,
      updatePrefs: (patch) => setPrefs((prev) => ({ ...prev, ...patch })),
      resetPrefs: () => {
        setPrefs(DEFAULT_PREFS);
        setActiveCollection(DEFAULT_PREFS.defaultCollection);
      },
      activeCollection,
      setActiveCollection,
    }),
    [prefs, activeCollection]
  );

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>;
}

export function usePreferences(): PrefContextValue {
  const ctx = useContext(PreferencesContext);
  if (!ctx) throw new Error("usePreferences must be used within PreferencesProvider");
  return ctx;
}
