import React, { useEffect, useState } from 'react';
import {
  Camera,
  Film,
  Video,
  Eye,
  Layers,
  ClipboardList,
  FileText,
  Microscope,
  ArrowRight,
  ShieldCheck,
  Clock,
  Download,
  Activity,
} from 'lucide-react';
import { Button } from '../components/ui/Button';
import { Card, CardHeader, CardTitle, CardContent } from '../components/ui/Card';
import { Badge } from '../components/ui/Badge';
import { api } from '../services/api';
import { ScreeningSession, Patient, MediaUploadItem } from '../types';
import { formatDateTime, downloadBlobAsFile } from '../lib/utils';
import { MANDATORY_DISCLAIMER } from '../components/vision/ObservationReportView';

interface HomeProps {
  onOpenPhotoAnalysis: () => void;
  onOpenVideoUpload: () => void;
  onOpenLiveVideo: () => void;
  onOpenEyeGaze: () => void;
  onOpenCombinedScreening: () => void;
  onStartAssessment: () => void;
  onViewResults: (sessionId?: string) => void;
  onViewReports: () => void;
  onViewAbout: () => void;
  onOpenResearchML?: () => void;
}

export const Home: React.FC<HomeProps> = ({
  onOpenPhotoAnalysis,
  onOpenVideoUpload,
  onOpenLiveVideo,
  onOpenEyeGaze,
  onOpenCombinedScreening,
  onStartAssessment,
  onViewResults,
  onViewReports,
  onViewAbout,
  onOpenResearchML,
}) => {
  const [recentSessions, setRecentSessions] = useState<ScreeningSession[]>([]);
  const [recentMedia, setRecentMedia] = useState<MediaUploadItem[]>([]);
  const [patients, setPatients] = useState<Patient[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  useEffect(() => {
    async function loadDashboardData() {
      setIsLoading(true);
      try {
        const [sessionList, patientList] = await Promise.all([
          api.listScreenings(),
          api.listPatients(),
        ]);
        setRecentSessions(sessionList.slice(0, 4));
        setPatients(patientList);

        const mediaLists = await Promise.all(
          patientList.slice(0, 5).map((p) => api.getPatientMedia(p.id).catch(() => []))
        );
        const mergedMedia = mediaLists
          .flat()
          .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
          .slice(0, 5);
        setRecentMedia(mergedMedia);
      } catch (err) {
        console.error('Failed to load dashboard summary:', err);
      } finally {
        setIsLoading(false);
      }
    }
    loadDashboardData();
  }, []);

  const getPatientInfo = (patientId: string): Patient | undefined =>
    patients.find((p) => p.id === patientId);

  const handleDownloadMediaPdf = async (mediaId: string) => {
    setDownloadingId(mediaId);
    try {
      const blob = await api.downloadMediaReportPdf(mediaId);
      downloadBlobAsFile(blob, `neuroscreen_cv_report_${mediaId.slice(0, 8)}.pdf`);
    } catch (err: any) {
      alert(`Download error: ${err.message}`);
    } finally {
      setDownloadingId(null);
    }
  };

  const handleDownloadSessionPdf = async (sessionId: string) => {
    setDownloadingId(sessionId);
    try {
      const blob = await api.downloadReportPdf(sessionId);
      downloadBlobAsFile(blob, `screening_summary_${sessionId.slice(0, 8)}.pdf`);
    } catch (err: any) {
      alert(`Download error: ${err.message}`);
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div className="space-y-12 pb-12">
      {/* 1. Hero Section */}
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-slate-900 via-teal-950 to-slate-900 text-white p-8 sm:p-12 shadow-xl border border-slate-800">
        <div className="absolute -right-24 -top-24 w-96 h-96 bg-teal-500/15 rounded-full blur-3xl pointer-events-none" />
        <div className="relative z-10 max-w-4xl space-y-5">
          <div className="inline-flex items-center gap-2 bg-teal-500/20 border border-teal-400/30 rounded-full px-3.5 py-1.5 text-xs font-bold text-teal-200">
            <Activity className="w-4 h-4 text-teal-300" />
            <span>Research-based developmental screening support — not a diagnosis.</span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-tight">
            NeuroScreen AI — Visual Observation & Screening Support
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
            Six integrated modules for ages 0–36 months: Photo Analysis, Video Analysis, Live Camera Tracking, Eye-Gaze Movement Detection, Developmental Questionnaire, and Combined Assessment Reporting — built on real OpenCV, MediaPipe, and audited ML models.
          </p>

          <div className="flex flex-wrap items-center gap-2.5 pt-2">
            <Button
              size="md"
              variant="primary"
              onClick={onOpenPhotoAnalysis}
              className="bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold border-0"
            >
              <Camera className="w-4 h-4 mr-1.5" /> Photo Analysis
            </Button>
            <Button
              size="md"
              variant="primary"
              onClick={onOpenVideoUpload}
              className="bg-indigo-500 hover:bg-indigo-400 text-white font-bold border-0"
            >
              <Film className="w-4 h-4 mr-1.5" /> Video Analysis
            </Button>
            <Button
              size="md"
              variant="primary"
              onClick={onOpenLiveVideo}
              className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold border-0"
            >
              <Video className="w-4 h-4 mr-1.5" /> Live Camera
            </Button>
            <Button
              size="md"
              variant="primary"
              onClick={onOpenEyeGaze}
              className="bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold border-0"
            >
              <Eye className="w-4 h-4 mr-1.5" /> Eye-Gaze
            </Button>
            <Button
              size="md"
              variant="outline"
              onClick={onStartAssessment}
              className="bg-white/10 hover:bg-white/20 text-white border-white/25"
            >
              <ClipboardList className="w-4 h-4 mr-1.5" /> Questionnaire
            </Button>
            <Button
              size="md"
              variant="outline"
              onClick={onOpenCombinedScreening}
              className="bg-white/10 hover:bg-white/20 text-white border-white/25"
            >
              <Layers className="w-4 h-4 mr-1.5" /> Combined Report
            </Button>
          </div>
        </div>
      </section>

      {/* 2. Six Major Input & Analysis Features */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
          <div>
            <span className="text-xs font-extrabold uppercase tracking-wider text-teal-700">
              Six Major Input & Analysis Modules
            </span>
            <h2 className="text-2xl font-extrabold text-slate-900">
              Visual Observation & Developmental Screening Workflows
            </h2>
          </div>
          <p className="text-xs font-semibold text-slate-600">
            Research-based developmental screening support — not a diagnosis.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {/* 1. Photo Analysis */}
          <Card className="border-2 border-teal-200 hover:border-teal-400 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-teal-50 text-teal-700 border border-teal-200 flex items-center justify-center mb-2">
                <Camera className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-teal-700">
                1. Photo Analysis
              </span>
              <CardTitle className="text-lg mt-0.5">Static Photo & Landmark Inspection</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Upload JPEG, PNG, or WEBP child photos. Uses OpenCV and existing MediaPipe models to extract available pose, hand, and eye/iris landmarks with canvas overlays and image-quality metrics.
              </p>
              <button
                type="button"
                onClick={onOpenPhotoAnalysis}
                className="w-full py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Photo Analysis</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>

          {/* 2. Video Analysis */}
          <Card className="border-2 border-indigo-200 hover:border-indigo-400 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-indigo-50 text-indigo-700 border border-indigo-200 flex items-center justify-center mb-2">
                <Film className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-indigo-700">
                2. Video Analysis
              </span>
              <CardTitle className="text-lg mt-0.5">Temporal Movement & Gesture Analysis</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Upload child videos (MP4, MOV, AVI, WEBM, MKV) to analyze pose changes, hand movements, gestures, and temporal movement features across frames with quality and missing-data reporting.
              </p>
              <button
                type="button"
                onClick={onOpenVideoUpload}
                className="w-full py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Video Analysis</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>

          {/* 3. Live Camera Analysis */}
          <Card className="border-2 border-emerald-200 hover:border-emerald-400 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center justify-center mb-2">
                <Video className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-emerald-700">
                3. Live Camera Analysis
              </span>
              <CardTitle className="text-lg mt-0.5">Consent-Gated Live Tracking Studio</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Enable camera access with guardian consent, see real-time MediaPipe Pose/Hand/Iris tracking overlays during capture, review playback, and analyze recorded sessions on the backend.
              </p>
              <button
                type="button"
                onClick={onOpenLiveVideo}
                className="w-full py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Live Camera</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>

          {/* 4. Eye-Gaze Movement Detection */}
          <Card className="border-2 border-cyan-200 hover:border-cyan-400 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-cyan-50 text-cyan-700 border border-cyan-200 flex items-center justify-center mb-2">
                <Eye className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-cyan-700">
                4. Eye-Gaze Movement Detection
              </span>
              <CardTitle className="text-lg mt-0.5">Iris Landmarks & Gaze Patterns Over Time</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Uses MediaPipe Face Landmarker eye/iris landmarks to plot estimated iris position, relative gaze direction, temporal gaze changes, coverage, quality, and unavailable observations. Non-diagnostic.
              </p>
              <button
                type="button"
                onClick={onOpenEyeGaze}
                className="w-full py-2.5 px-4 rounded-xl bg-cyan-600 hover:bg-cyan-700 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Eye-Gaze Detection</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>

          {/* 5. Questionnaire */}
          <Card className="border-2 border-amber-200 hover:border-amber-400 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-amber-50 text-amber-700 border border-amber-200 flex items-center justify-center mb-2">
                <ClipboardList className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-amber-700">
                5. Questionnaire
              </span>
              <CardTitle className="text-lg mt-0.5">Age-Appropriate Developmental Questions</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Complete Q-CHAT-10 screening questions with explicit under-12-month observation-only protection and eligible audited ML models for validated toddler ages 12–36 months.
              </p>
              <button
                type="button"
                onClick={onStartAssessment}
                className="w-full py-2.5 px-4 rounded-xl bg-amber-600 hover:bg-amber-700 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Questionnaire</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>

          {/* 6. Combined Assessment */}
          <Card className="border-2 border-slate-300 hover:border-slate-500 hover:shadow-md transition-all flex flex-col justify-between bg-white">
            <CardHeader>
              <div className="w-11 h-11 rounded-2xl bg-slate-100 text-slate-800 border border-slate-300 flex items-center justify-center mb-2">
                <Layers className="w-5 h-5" />
              </div>
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-slate-700">
                6. Combined Assessment
              </span>
              <CardTitle className="text-lg mt-0.5">11-Section Structured Report & PDF</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4 flex-1 flex flex-col justify-between">
              <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
                Compile Photo, Video, Live Camera, Eye-Gaze observations, and Questionnaire + audited ML results in strictly separated report sections with downloadable PDF export.
              </p>
              <button
                type="button"
                onClick={onOpenCombinedScreening}
                className="w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold flex items-center justify-center gap-2 transition-colors"
              >
                <span>Open Combined Assessment</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </CardContent>
          </Card>
        </div>
      </section>

      {/* 3. Research & Reports Bar */}
      <section className="bg-white rounded-3xl border border-slate-200 p-6 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
            Archives & Scientific Validation
          </span>
          <h3 className="text-base font-extrabold text-slate-900">
            Reports Archive, Screening Summaries & Audited Research ML Engine
          </h3>
        </div>
        <div className="flex flex-wrap gap-2.5">
          {onOpenResearchML && (
            <Button size="sm" variant="outline" onClick={onOpenResearchML}>
              <Microscope className="w-4 h-4 mr-1.5" /> Research & ML
            </Button>
          )}
          <Button size="sm" variant="outline" onClick={() => onViewResults()}>
            <FileText className="w-4 h-4 mr-1.5" /> Screening Results
          </Button>
          <Button size="sm" variant="outline" onClick={onViewReports}>
            Reports Archive
          </Button>
          <Button size="sm" variant="ghost" onClick={onViewAbout}>
            About
          </Button>
        </div>
      </section>

      {/* 4. Recent Visual Observations & Questionnaires */}
      {(recentMedia.length > 0 || recentSessions.length > 0) && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-3">
            <h3 className="text-lg font-extrabold text-slate-900 flex items-center gap-2">
              <Eye className="w-5 h-5 text-teal-600" />
              <span>Recent OpenCV & Eye-Gaze Observations</span>
            </h3>
            {isLoading ? (
              <p className="text-xs text-slate-500">Loading recent observations...</p>
            ) : recentMedia.length === 0 ? (
              <Card>
                <CardContent className="p-5 text-xs text-slate-500">
                  No OpenCV photo, video, or eye-gaze analyses saved yet.
                </CardContent>
              </Card>
            ) : (
              <div className="space-y-2.5">
                {recentMedia.map((m) => {
                  const p = getPatientInfo(m.patient_id);
                  return (
                    <Card key={m.id} className="hover:border-teal-300 transition-colors">
                      <CardContent className="p-4 flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <Badge variant={m.media_type === 'video' ? 'default' : 'success'}>
                              {m.media_type === 'video' ? 'Video' : 'Photo'}
                            </Badge>
                            <span className="font-bold text-xs text-slate-900 truncate">
                              {p?.anonymized_id || m.patient_id.slice(0, 8)} • {m.original_filename}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-500 mt-1">
                            {formatDateTime(m.created_at)} • Quality: {m.media_quality_status.replace(/_/g, ' ')}
                          </p>
                        </div>
                        <Button
                          size="sm"
                          variant="primary"
                          isLoading={downloadingId === m.id}
                          onClick={() => handleDownloadMediaPdf(m.id)}
                          className="bg-teal-600 hover:bg-teal-700 text-white shrink-0"
                        >
                          <Download className="w-3.5 h-3.5 mr-1" />
                          PDF
                        </Button>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}
          </div>

          <div className="space-y-3">
            <h3 className="text-lg font-extrabold text-slate-900 flex items-center gap-2">
              <Clock className="w-5 h-5 text-indigo-600" />
              <span>Recent Questionnaire Summaries</span>
            </h3>
            {recentSessions.length === 0 ? (
              <Card>
                <CardContent className="p-5 text-xs text-slate-500">
                  No questionnaire sessions recorded yet.
                </CardContent>
              </Card>
            ) : (
              <div className="space-y-2.5">
                {recentSessions.map((session) => {
                  const p = getPatientInfo(session.patient_id);
                  return (
                    <Card key={session.id} className="hover:border-indigo-300 transition-colors">
                      <CardContent className="p-4 flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <span className="font-bold text-xs text-slate-900 block truncate">
                            Participant {p?.anonymized_id || session.patient_id.slice(0, 8)} ({p ? `${p.age_months}m` : 'Age N/A'})
                          </span>
                          <p className="text-[11px] text-slate-500 mt-1">
                            {formatDateTime(session.created_at)} • {session.risk_tier.replace(/_/g, ' ')}
                          </p>
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          <Button size="sm" variant="outline" onClick={() => onViewResults(session.id)}>
                            View
                          </Button>
                          <Button
                            size="sm"
                            variant="primary"
                            isLoading={downloadingId === session.id}
                            onClick={() => handleDownloadSessionPdf(session.id)}
                          >
                            <Download className="w-3.5 h-3.5" />
                          </Button>
                        </div>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}
          </div>
        </section>
      )}

      {/* 5. Mandatory Non-Diagnostic Safeguard Banner */}
      <section className="rounded-2xl bg-amber-50 border border-amber-300 p-6 flex items-start gap-4">
        <ShieldCheck className="w-6 h-6 text-amber-700 shrink-0 mt-0.5" />
        <div className="space-y-1.5">
          <h3 className="text-sm font-extrabold text-amber-950">
            Research-based developmental screening support — not a diagnosis.
          </h3>
          <p className="text-xs text-amber-900 leading-relaxed font-medium">
            {MANDATORY_DISCLAIMER}
          </p>
        </div>
      </section>
    </div>
  );
};
