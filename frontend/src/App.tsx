import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppLayout } from "./components/layout/AppLayout";
import { AppProvider } from "./context/AppContext";
import { AIInvestigation } from "./pages/AIInvestigation";
import { Dashboard } from "./pages/Dashboard";
import { Investigations } from "./pages/Investigations";
import { Reports } from "./pages/Reports";
import { Settings } from "./pages/Settings";
import { TransactionDetails } from "./pages/TransactionDetails";
import { Transactions } from "./pages/Transactions";
import { Upload } from "./pages/Upload";

export default function App() {
  return (
    <BrowserRouter>
      <AppProvider>
        <AppLayout>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/transactions" element={<Transactions />} />
            <Route path="/transactions/:transactionId" element={<TransactionDetails />} />
            <Route path="/upload" element={<Upload />} />
            <Route path="/investigations" element={<Investigations />} />
            <Route path="/ai-assistant" element={<AIInvestigation />} />
            <Route path="/reports" element={<Reports />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppLayout>
      </AppProvider>
    </BrowserRouter>
  );
}
