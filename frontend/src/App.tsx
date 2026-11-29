import React, { useState, useEffect } from 'react';
import { Navbar, SimpleNavTab } from './components/layout/Navbar';
import { Footer } from './components/layout/Footer';
import { Home } from './pages/Home';
import { About } from './pages/About';
import { SimpleAssessment } from './pages/SimpleAssessment';
import { LiveVideoAssessment } from './pages/LiveVideoAssessment';
import { PhotoAnalysisPage } from './pages/PhotoAnalysisPage';
import { VideoUploadAnalysisPage } from './pages/VideoUploadAnalysisPage';
import { EyeGazeAnalysisPage } from './pages/EyeGazeAnalysisPage';
import { CombinedScreeningPage } from './pages/CombinedScreeningPage';
import { AssessmentResults } from './pages/AssessmentResults';
import { ReportsArchive } from './pages/ReportsArchive';
import { MLResearchHub } from './components/research/MLResearchHub';
import { api } from './services/api';

const ROUTE_TO_TAB: Record<string, SimpleNavTab> = {
  '/': 'home',
  '/home': 'home',
  '/photo': 'photo',
  '/photo-analysis': 'photo',
  '/video': 'video-upload',
  '/video-analysis': 'video-upload',
  '/live-camera': 'video',
  '/eye-gaze': 'eye-gaze',
  '/assessments': 'assessment',
  '/assessment': 'assessment',
  '/questionnaire': 'assessment',
  '/combined': 'combined',
  '/combined-assessment': 'combined',
  '/results': 'results',
  '/reports': 'reports',
  '/research-ml': 'research-ml',
  '/about': 'about',
};

const TAB_TO_PATH: Record<SimpleNavTab, string> = {
  home: '/',
  photo: '/photo',
  'video-upload': '/video',
  video: '/live-camera',
  'eye-gaze': '/eye-gaze',
  assessment: '/assessments',
  combined: '/combined',
  results: '/results',
  reports: '/reports',
  'research-ml': '/research-ml',
  about: '/about',
};

function resolveTabFromLocation(): SimpleNavTab {
  const hashClean = window.location.hash.replace(/^#/, '').toLowerCase();
  if (hashClean) {
    const hashPath = hashClean.startsWith('/') ? hashClean : `/${hashClean}`;
    if (ROUTE_TO_TAB[hashPath]) return ROUTE_TO_TAB[hashPath];
  }
  const pathClean = window.location.pathname.toLowerCase().replace(/\/+$/, '') || '/';
  return ROUTE_TO_TAB[pathClean] || 'home';
}

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<SimpleNavTab>(() => resolveTabFromLocation());
  const [selectedSessionId, setSelectedSessionId] = useState<string | undefined>(undefined);
  const [selectedPatientId, setSelectedPatientId] = useState<string | undefined>(undefined);

  useEffect(() => {
    // Initialize private browser-scoped screening session silently without login
    api.ensureSession().catch(() => {});

    const handlePopState = () => {
      setCurrentTab(resolveTabFromLocation());
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const navigateToTab = (tab: SimpleNavTab) => {
    setCurrentTab(tab);
    const targetPath = TAB_TO_PATH[tab] || '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, '', targetPath);
    }
  };

  const handleStartAssessmentWithPatient = (patientId?: string) => {
    setSelectedPatientId(patientId);
    navigateToTab('assessment');
  };

  const handleOpenLiveVideo = () => {
    navigateToTab('video');
  };

  const handleViewResults = (sessionId?: string) => {
    if (sessionId) {
      setSelectedSessionId(sessionId);
    }
    navigateToTab('results');
  };

  const handleViewReports = () => {
    navigateToTab('reports');
  };

  const handleViewAbout = () => {
    navigateToTab('about');
  };

  const handleCompleteScreening = (sessionId: string) => {
    setSelectedSessionId(sessionId);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 font-sans antialiased">
      <Navbar
        currentTab={currentTab}
        onSelectTab={navigateToTab}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 pt-8 pb-16">
        {currentTab === 'home' && (
          <Home
            onOpenPhotoAnalysis={() => navigateToTab('photo')}
            onOpenVideoUpload={() => navigateToTab('video-upload')}
            onOpenLiveVideo={handleOpenLiveVideo}
            onOpenEyeGaze={() => navigateToTab('eye-gaze')}
            onOpenCombinedScreening={() => navigateToTab('combined')}
            onStartAssessment={() => handleStartAssessmentWithPatient()}
            onViewResults={handleViewResults}
            onViewReports={handleViewReports}
            onViewAbout={handleViewAbout}
            onOpenResearchML={() => navigateToTab('research-ml')}
          />
        )}

        {currentTab === 'photo' && (
          <PhotoAnalysisPage
            onNavigateToVideo={() => navigateToTab('video-upload')}
          />
        )}

        {currentTab === 'video-upload' && (
          <VideoUploadAnalysisPage
            onNavigateToLiveCamera={() => navigateToTab('video')}
          />
        )}

        {currentTab === 'eye-gaze' && <EyeGazeAnalysisPage />}

        {currentTab === 'combined' && (
          <CombinedScreeningPage
            onNavigateToPhoto={() => navigateToTab('photo')}
            onNavigateToVideoUpload={() => navigateToTab('video-upload')}
            onNavigateToLiveCamera={() => navigateToTab('video')}
            onNavigateToEyeGaze={() => navigateToTab('eye-gaze')}
          />
        )}

        {currentTab === 'about' && (
          <About onOpenResearchML={() => navigateToTab('research-ml')} />
        )}

        {currentTab === 'assessment' && (
          <SimpleAssessment
            initialPatientId={selectedPatientId}
            onCompleteScreening={handleCompleteScreening}
            onNavigateToResults={handleViewResults}
          />
        )}

        {currentTab === 'video' && (
          <LiveVideoAssessment
            onNavigateToAssessment={() => handleStartAssessmentWithPatient()}
          />
        )}

        {currentTab === 'results' && (
          <AssessmentResults
            initialSessionId={selectedSessionId}
            onNavigateToAssessment={() => handleStartAssessmentWithPatient()}
            onNavigateToCombined={() => navigateToTab('combined')}
            onNavigateToReports={() => navigateToTab('reports')}
          />
        )}

        {currentTab === 'reports' && (
          <ReportsArchive
            onSelectSession={(sessionId) => handleViewResults(sessionId)}
            onNavigateToAssessment={() => handleStartAssessmentWithPatient()}
          />
        )}

        {currentTab === 'research-ml' && (
          <MLResearchHub
            onNavigateToAssessment={() => handleStartAssessmentWithPatient()}
          />
        )}
      </main>

      <Footer />
    </div>
  );
};

export default App;
