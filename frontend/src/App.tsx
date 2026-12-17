import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import Navbar from './components/Navbar';
import DurationPredictorPage from './pages/DurationPredictorPage';
import OutcomeAnalyzerPage from './pages/OutcomeAnalyzerPage';
import PrecedentExplorerPage from './pages/PrecedentExplorerPage';

export default function App(): React.JSX.Element {
  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-app-bg text-text-main">
        <Navbar />

        <main className="flex-1 max-w-[1400px] w-full mx-auto px-3.5 sm:px-6 md:px-8 py-4 sm:py-6 md:py-7">
          <Routes>
            <Route path="/" element={<Navigate to="/precedents" replace />} />
            <Route path="/duration" element={<DurationPredictorPage />} />
            <Route path="/outcome" element={<OutcomeAnalyzerPage />} />
            <Route path="/precedents" element={<PrecedentExplorerPage />} />
            <Route path="*" element={<Navigate to="/precedents" replace />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
