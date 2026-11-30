import React, { useEffect, useState } from 'react';
import {
  Download,
  Printer,
  CheckCircle2,
  AlertTriangle,
  Layers,
  ArrowRight,
  ClipboardList,
  Camera,
  Film,
  FileText,
} from 'lucide-react';
import { Card, CardHeader, CardTitle, CardContent } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Badge } from '../components/ui/Badge';
import { Alert } from '../components/ui/Alert';
import { api } from '../services/api';
import {
  MediaUploadItem,
  Patient,
  ScreeningDetail,
  ScreeningSession,
} from '../types';
import { formatDateTime, downloadBlobAsFile } from '../lib/utils';
import { ObservationReportView } from '../components/vision/ObservationReportView';

interface AssessmentResultsProps {
  initialSessionId?: string;
  onNavigateToAssessment?: () => void;
  onNavigateToCombined?: () => void;
  onNavigateToReports?: () => void;
}

export const AssessmentResults: React.FC<AssessmentResultsProps> = ({
  initialSessionId,
  onNavigateToAssessment,
  onNavigateToCombined,
  onNavigateToReports,
}) => {
  const [sessions, setSessions] = useState<ScreeningSession[]>([]);
  const [patients, setPatients] = useState<Patient[]>([]);
  const [mediaRecords, setMediaRecords] = useState<MediaUploadItem[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string>(initialSessionId || '');
  const [sessionDetail, setSessionDetail] = useState<ScreeningDetail | null>(null);
  const [selectedMedia, setSelectedMedia] = useState<MediaUploadItem | null>(null);
  const [selectedMediaPreviewUrl, setSelectedMediaPreviewUrl] = useState<string | null>(null);
  const [activeSection, setActiveSection] = useState<'questionnaire' | 'media'>('questionnaire');

  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState<boolean>(false);

  useEffect(() => {
    return () => {
      if (selectedMediaPreviewUrl) URL.revokeObjectURL(selectedMediaPreviewUrl);
    };
  }, [selectedMediaPreviewUrl]);

  const loadDetail = async (sessionId: string) => {
    try {
      const data = await api.getScreeningDetail(sessionId);
      setSessionDetail(data);
    } catch (err: any) {
      setError(err?.message || 'Failed to retrieve assessment details.');
    }
  };

  const handleSelectMediaItem = async (item: MediaUploadItem) => {
    try {
      const detail = await api.getMediaDetails(item.id);
      setSelectedMedia(detail);
      setActiveSection('media');
      if (detail.media_type === 'image') {
        const blob = await api.fetchMediaBlob(detail.id);
        setSelectedMediaPreviewUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(blob);
        });
      }
    } catch (err: any) {
      setError(err?.message || 'Unable to load visual observation record.');
    }
  };

  useEffect(() => {
    async function loadAllResults() {
      setIsLoading(true);
      setError(null);
      try {
        const [screenList, patList] = await Promise.all([
          api.listScreenings(),
          api.listPatients(),
        ]);
        setSessions(screenList);
        setPatients(patList);

        const mediaLists = await Promise.all(
          patList.map((p) => api.getPatientMedia(p.id).catch(() => []))
        );
        const flatMedia = mediaLists
          .flat()
          .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());
        setMediaRecords(flatMedia);

        if (screenList.length > 0) {
          const targetId =
            initialSessionId && screenList.some((s) => s.id === initialSessionId)
              ? initialSessionId
              : screenList[0].id;
          setSelectedSessionId(targetId);
          await loadDetail(targetId);
          setActiveSection('questionnaire');
        } else if (flatMedia.length > 0) {
          await handleSelectMediaItem(flatMedia[0]);
          setActiveSection('media');
        }
      } catch (err: any) {
        setError(err?.message || 'Unable to retrieve completed assessments.');
      } finally {
        setIsLoading(false);
      }
    }
    loadAllResults();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialSessionId]);

  const handleSessionChange = (newId: string) => {
    setSelectedSessionId(newId);
    loadDetail(newId);
    setActiveSection('questionnaire');
  };

  const handleDownloadSessionPdf = async () => {
    if (!selectedSessionId) return;
    setIsDownloadingPdf(true);
    try {
      const blob = await api.downloadReportPdf(selectedSessionId);
      downloadBlobAsFile(blob, `screening_summary_${selectedSessionId.slice(0, 8)}.pdf`);
    } catch (err: any) {
      setError(`PDF download failed: ${err?.message || 'Unknown error'}`);
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  const handleDownloadCombinedPdf = async (patientId: string) => {
    setIsDownloadingPdf(true);
    try {
      const blob = await api.downloadCombinedScreeningPdf(patientId, selectedSessionId || undefined);
      downloadBlobAsFile(blob, `combined_screening_report_${patientId.slice(0, 8)}.pdf`);
    } catch (err: any) {
      setError(`Combined PDF download failed: ${err?.message || 'Unknown error'}`);
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  const currentSession = sessionDetail?.session;
  const currentPatient = patients.find((p) => p.id === currentSession?.patient_id);
  const behFeature = sessionDetail?.features?.find((f) => f.modality_type === 'behavioral');
  const rawBeh = behFeature?.raw_metrics || {};
  const qchatAnswers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    .map((n) => rawBeh[`a${n}`] ?? rawBeh[`A${n}`])
    .filter((v) => v === 0 || v === 1);
  const qchatTotal = qchatAnswers.length === 10 ? qchatAnswers.reduce((a, b) => a + b, 0) : null;
  const primaryExp = sessionDetail?.explanations?.[0];

  const getTriageInfo = (tier?: string) => {
    if (tier === 'OBSERVATION_ONLY_UNDER_12M') {
      return {
        title: 'Developmental Observation Record (Infant < 12 Months)',
        badge: <Badge variant="default">Observation Only (&lt;12 Months)</Badge>,
        color: 'bg-sky-50/70 border-sky-200 text-sky-950',
        summary:
          'Standardized Q-CHAT-10 screening probabilities are withheld under 12 months. Recorded responses serve as baseline developmental observations only.',
        recommendation:
          'Review baseline observations during routine well-child visits and re-screen at 12–18 months.',
      };
    }
    if (tier === 'OUTSIDE_VALIDATED_AGE_RANGE' || tier === 'OUTSIDE_VALIDATED_AGE_RANGE_OVER_36M') {
      return {
        title: 'Outside Validated Toddler Questionnaire Range (> 36 Months)',
        badge: <Badge variant="warning">Outside 12–36m Validation Window</Badge>,
        color: 'bg-amber-50/70 border-amber-200 text-amber-950',
        summary:
          'Toddler questionnaire ML models are restricted to ages 12–36 months; automated risk scoring is withheld.',
        recommendation:
          'Use age-appropriate school/pediatric evaluation pathways with a licensed specialist.',
      };
    }
    if (tier === 'LOW' || tier === 'LOW_LIKELIHOOD' || tier === 'LOWER_PREDICTED_RISK') {
      return {
        title: 'Lower Predicted Questionnaire Screening Tier',
        badge: <Badge variant="success">Lower Screening Indicator</Badge>,
        color: 'bg-emerald-50/70 border-emerald-200 text-emerald-950',
        summary:
          'Questionnaire responses fell below elevated toddler Q-CHAT screening thresholds. Continue routine developmental monitoring.',
        recommendation:
          'Maintain scheduled pediatric developmental checkups. This screening summary is not a diagnosis.',
      };
    }
    if (tier === 'ELEVATED' || tier === 'MODERATE_MONITOR') {
      return {
        title: 'Elevated Questionnaire Screening Tier — Monitoring Recommended',
        badge: <Badge variant="warning">Monitoring Recommended</Badge>,
        color: 'bg-amber-50/70 border-amber-200 text-amber-950',
        summary:
          'Caregiver responses noted several social-communication indicators worth discussing with a pediatrician.',
        recommendation:
          'Share this summary with your pediatrician or developmental specialist for individualized guidance.',
      };
    }
    return {
      title: 'Elevated Questionnaire Screening Tier — Follow-Up Suggested',
      badge: <Badge variant="danger">Professional Follow-Up Suggested</Badge>,
      color: 'bg-rose-50/70 border-rose-200 text-rose-950',
      summary:
        'Multiple questionnaire responses crossed toddler screening thresholds. Only a qualified clinician can diagnose developmental conditions.',
      recommendation:
        'Consult a licensed developmental pediatrician, child neurologist, or clinical psychologist (e.g., ADOS-2 / ADI-R assessment).',
    };
  };

  if (isLoading) {
    return (
      <div className="py-20 text-center space-y-3">
        <div className="w-8 h-8 border-2 border-teal-600 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-xs text-slate-500 font-medium">Loading completed assessments & results...</p>
      </div>
    );
  }

  if (sessions.length === 0 && mediaRecords.length === 0) {
    return (
      <div className="max-w-lg mx-auto py-16 text-center space-y-4">
        <div className="w-14 h-14 rounded-2xl bg-teal-50 text-teal-600 flex items-center justify-center mx-auto">
          <ClipboardList className="w-7 h-7" />
        </div>
        <h2 className="text-xl font-bold text-slate-900">No Assessments Completed Yet</h2>
        <p className="text-xs text-slate-600 leading-relaxed">
          Complete a developmental questionnaire, OpenCV photo/video/live-camera analysis, eye-gaze session, or combined assessment in this browser session to inspect real results here.
        </p>
        <div className="flex flex-wrap justify-center gap-3 pt-2">
          {onNavigateToAssessment && (
            <Button variant="primary" onClick={onNavigateToAssessment} className="bg-teal-600 text-white">
              Start Questionnaire Assessment <ArrowRight className="w-4 h-4 ml-1.5" />
            </Button>
          )}
          {onNavigateToCombined && (
            <Button variant="outline" onClick={onNavigateToCombined}>
              Open Combined Assessment
            </Button>
          )}
        </div>
      </div>
    );
  }

  const triage = getTriageInfo(currentSession?.risk_tier);

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 bg-teal-50 text-teal-700 border border-teal-200 px-3 py-1 rounded-full text-xs font-semibold mb-2">
            <CheckCircle2 className="w-4 h-4 text-teal-600" />
            <span>Assessment Results & Observation Reports</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
            Completed Results Center
          </h1>
          <p className="text-xs sm:text-sm text-slate-600 mt-1">
            Research-based developmental screening support — not a diagnosis. Inspect real questionnaire results, OpenCV visual observations, and downloadable reports.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {onNavigateToCombined && (
            <Button variant="outline" size="sm" onClick={onNavigateToCombined}>
              <Layers className="w-4 h-4 mr-1.5" /> Combined Assessment
            </Button>
          )}
          {onNavigateToReports && (
            <Button variant="outline" size="sm" onClick={onNavigateToReports}>
              <FileText className="w-4 h-4 mr-1.5" /> Reports Archive
            </Button>
          )}
        </div>
      </div>

      {error && (
        <Alert variant="danger" title="Notice">
          {error}
        </Alert>
      )}

      {/* Mode Switcher: Questionnaire Sessions vs Visual OpenCV Records */}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => setActiveSection('questionnaire')}
          className={`px-4 py-2 rounded-xl text-xs font-bold border transition-colors ${
            activeSection === 'questionnaire'
              ? 'bg-teal-600 text-white border-teal-600'
              : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
          }`}
        >
          Questionnaire Assessments ({sessions.length})
        </button>
        <button
          type="button"
          onClick={() => {
            setActiveSection('media');
            if (!selectedMedia && mediaRecords.length > 0) {
              handleSelectMediaItem(mediaRecords[0]);
            }
          }}
          className={`px-4 py-2 rounded-xl text-xs font-bold border transition-colors ${
            activeSection === 'media'
              ? 'bg-indigo-600 text-white border-indigo-600'
              : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
          }`}
        >
          OpenCV Photo, Video, Live Camera & Eye-Gaze ({mediaRecords.length})
        </button>
      </div>

      {/* SECTION A: QUESTIONNAIRE ASSESSMENT RESULTS */}
      {activeSection === 'questionnaire' && (
        sessions.length === 0 ? (
          <Card>
            <CardContent className="py-12 text-center space-y-3">
              <p className="text-sm font-semibold text-slate-700">No questionnaire assessments recorded yet in this session.</p>
              {onNavigateToAssessment && (
                <Button variant="primary" onClick={onNavigateToAssessment} className="bg-teal-600 text-white text-xs">
                  Start Questionnaire Assessment
                </Button>
              )}
            </CardContent>
          </Card>
        ) : (
          <div className="space-y-6">
            {/* Session Selector */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-white p-4 rounded-2xl border border-slate-200 shadow-xs">
              <div className="flex items-center gap-2">
                <label className="text-xs font-bold text-slate-600 uppercase tracking-wider">Assessment Session:</label>
                <select
                  value={selectedSessionId}
                  onChange={(e) => handleSessionChange(e.target.value)}
                  className="text-xs font-semibold bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5"
                >
                  {sessions.map((s) => {
                    const pat = patients.find((p) => p.id === s.patient_id);
                    return (
                      <option key={s.id} value={s.id}>
                        {pat?.anonymized_id || s.patient_id.slice(0, 8)} — {s.risk_tier.replace(/_/g, ' ')} ({formatDateTime(s.created_at)})
                      </option>
                    );
                  })}
                </select>
              </div>

              {currentPatient && (
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => handleDownloadCombinedPdf(currentPatient.id)}
                  isLoading={isDownloadingPdf}
                  className="bg-slate-900 hover:bg-slate-800 text-white text-xs"
                >
                  <Download className="w-3.5 h-3.5 mr-1.5" /> Download 11-Section Combined PDF
                </Button>
              )}
            </div>

            {currentPatient && currentSession && (
              <Card className="border-slate-200">
                <CardContent className="p-4 sm:p-6 grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
                  <div>
                    <span className="text-slate-400 font-bold uppercase text-[10px] block">Participant ID</span>
                    <span className="font-extrabold text-slate-900 text-sm">{currentPatient.anonymized_id}</span>
                  </div>
                  <div>
                    <span className="text-slate-400 font-bold uppercase text-[10px] block">Age</span>
                    <span className="font-extrabold text-slate-900 text-sm">{currentPatient.age_months} months</span>
                  </div>
                  <div>
                    <span className="text-slate-400 font-bold uppercase text-[10px] block">Q-CHAT-10 Total</span>
                    <span className="font-extrabold text-slate-900 text-sm">
                      {qchatTotal !== null ? `${qchatTotal} / 10` : 'Recorded'}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-400 font-bold uppercase text-[10px] block">Completed At</span>
                    <span className="font-bold text-slate-900 text-sm">{formatDateTime(currentSession.created_at)}</span>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Triage & Report Actions */}
            <Card className={`border ${triage.color} overflow-hidden shadow-sm`}>
              <CardHeader className="py-4 px-6 border-b border-inherit bg-white/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <span className="text-xs uppercase font-bold tracking-wider opacity-70 block mb-1">
                    Questionnaire Screening Output
                  </span>
                  <CardTitle className="text-xl font-black">{triage.title}</CardTitle>
                </div>
                <div>{triage.badge}</div>
              </CardHeader>
              <CardContent className="p-6 space-y-4">
                <p className="text-sm leading-relaxed">{triage.summary}</p>
                <div className="p-4 rounded-xl bg-white/80 border border-inherit space-y-1">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-900">
                    Follow-Up Guidance:
                  </h4>
                  <p className="text-xs text-slate-700 leading-relaxed">{triage.recommendation}</p>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-4 pt-2 text-xs">
                  <div className="flex flex-wrap items-center gap-4">
                    <span>
                      Model Score:{' '}
                      <strong>
                        {currentSession?.composite_risk_score !== null && currentSession?.composite_risk_score !== undefined
                          ? `${(currentSession.composite_risk_score * 100).toFixed(1)}%`
                          : 'Suspended / Observation Only'}
                      </strong>
                    </span>
                    <span>
                      Model / Protocol: <strong>{currentSession?.model_version || 'N/A'}</strong>
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <Button variant="outline" size="sm" onClick={() => window.print()} className="text-xs bg-white">
                      <Printer className="w-3.5 h-3.5 mr-1.5" /> Print
                    </Button>
                    <Button
                      variant="primary"
                      size="sm"
                      onClick={handleDownloadSessionPdf}
                      isLoading={isDownloadingPdf}
                      className="bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold"
                    >
                      <Download className="w-3.5 h-3.5 mr-1.5" /> Download PDF Report
                    </Button>
                  </div>
                </div>
              </CardContent>
            </Card>

            {/* Real Explainability Breakdown */}
            {primaryExp && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">
                    Model Explanation ({primaryExp.method}) — Questionnaire Features Only
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-3 text-xs">
                  <p className="text-slate-700">{primaryExp.summary_narrative}</p>
                  {primaryExp.feature_importances && primaryExp.feature_importances.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {primaryExp.feature_importances.slice(0, 6).map((fi: any, idx: number) => {
                        const rawScore = fi.contribution ?? fi.importance_value ?? fi.abs_contribution;
                        const scoreText = typeof rawScore === 'number' ? rawScore.toFixed(4) : String(rawScore ?? '—');
                        return (
                          <div key={idx} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 flex justify-between gap-2">
                            <span className="font-semibold text-slate-800">
                              {fi.feature_display_name || fi.display_name || fi.feature || fi.feature_name || 'Feature'}
                            </span>
                            <span className="text-slate-600 font-mono">{scoreText}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </CardContent>
              </Card>
            )}
          </div>
        )
      )}

      {/* SECTION B: OPENCV PHOTO / VIDEO / LIVE CAMERA / EYE-GAZE RESULTS */}
      {activeSection === 'media' && (
        mediaRecords.length === 0 ? (
          <Card>
            <CardContent className="py-12 text-center text-xs text-slate-500">
              No Photo, Video, Live Camera, or Eye-Gaze observations recorded yet in this session.
            </CardContent>
          </Card>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-4 space-y-2.5">
              <h3 className="text-sm font-bold text-slate-800">Recorded OpenCV Sessions ({mediaRecords.length})</h3>
              {mediaRecords.map((m) => {
                const pat = patients.find((p) => p.id === m.patient_id);
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => handleSelectMediaItem(m)}
                    className={`w-full text-left p-3 rounded-xl border text-xs transition-colors flex items-center justify-between gap-2 ${
                      selectedMedia?.id === m.id
                        ? 'bg-indigo-50 border-indigo-400 text-indigo-950 font-semibold'
                        : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-700'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        {m.media_type === 'image' ? <Camera className="w-3.5 h-3.5 text-teal-600" /> : <Film className="w-3.5 h-3.5 text-indigo-600" />}
                        <span className="truncate">{m.original_filename}</span>
                      </div>
                      <p className="text-[11px] text-slate-500 mt-0.5">
                        {pat?.anonymized_id || m.patient_id.slice(0, 8)} • {formatDateTime(m.created_at)}
                      </p>
                    </div>
                    <Badge variant="outline">{m.media_type}</Badge>
                  </button>
                );
              })}
            </div>

            <div className="lg:col-span-8">
              {selectedMedia ? (
                <ObservationReportView
                  media={selectedMedia}
                  patient={patients.find((p) => p.id === selectedMedia.patient_id)}
                  previewImageUrl={selectedMediaPreviewUrl}
                />
              ) : (
                <Card>
                  <CardContent className="py-12 text-center text-xs text-slate-500">
                    Select a recorded OpenCV observation on the left to inspect detailed landmarks and download PDF.
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        )
      )}

      {/* Mandatory Notice */}
      <div className="p-4 rounded-2xl bg-amber-50/80 border border-amber-200 flex items-start gap-3 text-amber-900 text-xs">
        <AlertTriangle className="w-5 h-5 text-amber-700 flex-shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          <strong>Research-based developmental screening support — not a diagnosis.</strong>{' '}
          NeuroScreen AI does not diagnose autism or replace a qualified professional evaluation.
        </p>
      </div>
    </div>
  );
};
