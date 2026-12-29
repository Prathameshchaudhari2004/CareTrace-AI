import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui";

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || "Unexpected rendering error." };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Error captured in state for user recovery without leaking internals
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[360px] flex-col items-center justify-center p-8 text-center">
          <AlertTriangle className="h-8 w-8 text-err mb-3" />
          <h2 className="text-[16px] font-semibold text-ink">View encountered an unexpected error</h2>
          <p className="mt-1 max-w-md text-[13px] text-ink-secondary">{this.state.message}</p>
          <Button
            className="mt-4"
            variant="secondary"
            size="sm"
            onClick={() => this.setState({ hasError: false, message: "" })}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Reload view
          </Button>
        </div>
      );
    }
    return this.props.children;
  }
}
