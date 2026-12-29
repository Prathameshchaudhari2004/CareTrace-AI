import * as Tooltip from "@radix-ui/react-tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { lazy, Suspense } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { PreferencesProvider } from "@/hooks/usePreferences";
import { AppShell } from "@/layouts/AppShell";

const OverviewPage = lazy(() => import("@/pages/OverviewPage"));
const DocumentsPage = lazy(() => import("@/pages/DocumentsPage"));
const RetrievalPlaygroundPage = lazy(() => import("@/pages/RetrievalPlaygroundPage"));
const AskCareTracePage = lazy(() => import("@/pages/AskCareTracePage"));
const EvaluationLabPage = lazy(() => import("@/pages/EvaluationLabPage"));
const ExperimentsPage = lazy(() => import("@/pages/ExperimentsPage"));
const FailureAnalysisPage = lazy(() => import("@/pages/FailureAnalysisPage"));
const RegressionReportsPage = lazy(() => import("@/pages/RegressionReportsPage"));
const SettingsPage = lazy(() => import("@/pages/SettingsPage"));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

function RouteFallback() {
  return (
    <div className="space-y-4">
      <div className="h-9 w-56 animate-pulse rounded bg-surface-subtle" />
      <div className="h-24 w-full animate-pulse rounded-md bg-surface-subtle" />
      <div className="h-64 w-full animate-pulse rounded-md bg-surface-subtle" />
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Tooltip.Provider delayDuration={200}>
        <PreferencesProvider>
          <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
            <AppShell>
              <Suspense fallback={<RouteFallback />}>
                <Routes>
                  <Route path="/" element={<Navigate to="/overview" replace />} />
                  <Route path="/overview" element={<OverviewPage />} />
                  <Route path="/documents" element={<DocumentsPage />} />
                  <Route path="/playground" element={<RetrievalPlaygroundPage />} />
                  <Route path="/ask" element={<AskCareTracePage />} />
                  <Route path="/evaluations" element={<EvaluationLabPage />} />
                  <Route path="/experiments" element={<ExperimentsPage />} />
                  <Route path="/failures" element={<FailureAnalysisPage />} />
                  <Route path="/regressions" element={<RegressionReportsPage />} />
                  <Route path="/settings" element={<SettingsPage />} />
                  <Route path="*" element={<Navigate to="/overview" replace />} />
                </Routes>
              </Suspense>
            </AppShell>
          </BrowserRouter>
          <Toaster position="bottom-right" richColors closeButton />
        </PreferencesProvider>
      </Tooltip.Provider>
    </QueryClientProvider>
  );
}
