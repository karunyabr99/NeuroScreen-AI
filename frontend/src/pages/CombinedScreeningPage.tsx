import React, { useEffect, useState } from 'react';
import {
  Layers,
  Camera,
  Film,
  Video,
  Eye,
  ClipboardList,
  ShieldAlert,
  Download,
  CheckCircle2,
  AlertTriangle,
  Cpu,
  RotateCw,
  ArrowRight,
} from 'lucide-react';
import { api } from '../services/api';
import {
  CombinedScreeningReport,
  MediaUploadItem,
  ModelAuditItem,
  Patient,
} from '../types';
import { ParticipantConsentBar } from '../components/vision/ParticipantConsentBar';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { Badge } from '../components/ui/Badge';
import { downloadBlobAsFile } from '../lib/utils';

interface CombinedScreeningPageProps {
  onNavigateToPhoto: () => void;
  onNavigateToVideoUpload: () => void;
  onNavigateToLiveCamera: () => void;
  onNavigateToEyeGaze: () => void;
}

const PHASE5_DISCLAIMER =
  'NeuroScreen AI is a developmental screening-support and experimental observation platform. It does not diagnose autism or replace a qualified professional assessment.';

const QCHAT_ITEMS: Array<{
  key: 'a1' | 'a2' | 'a3' | 'a4' | 'a5' | 'a6' | 'a7' | 'a8' | 'a9' | 'a10';
  code: string;
  title: string;
  question: string;
  options: Array<{ label: string; score: 0 | 1 }>;
}> = [
  {
    key: 'a1',
    code: 'A1',
    title: 'Response to Name',
    question: 'Does your child look at you when you call his/her name?',
    options: [
      { label: 'Always (Typical)', score: 0 },
      { label: 'Usually (Typical)', score: 0 },
      { label: 'Sometimes (Indicator)', score: 1 },
      { label: 'Rarely (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a2',
    code: 'A2',
    title: 'Eye Contact Quality',
    question: 'How easy is it for you to get eye contact with your child?',
    options: [
      { label: 'Very easy (Typical)', score: 0 },
      { label: 'Quite easy (Typical)', score: 0 },
      { label: 'Quite difficult (Indicator)', score: 1 },
      { label: 'Very difficult (Indicator)', score: 1 },
      { label: 'Impossible (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a3',
    code: 'A3',
    title: 'Pointing to Request Wants',
    question: 'Does your child point to indicate that s/he wants something (e.g., an out-of-reach toy)?',
    options: [
      { label: 'Many times a day (Typical)', score: 0 },
      { label: 'A few times a day (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'Less than once a week (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a4',
    code: 'A4',
    title: 'Pointing to Share Interest',
    question: 'Does your child point to share interest with you (e.g., pointing at an interesting sight)?',
    options: [
      { label: 'Many times a day (Typical)', score: 0 },
      { label: 'A few times a day (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'Less than once a week (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a5',
    code: 'A5',
    title: 'Pretend Play',
    question: 'Does your child pretend (e.g., care for dolls, talk on a toy phone)?',
    options: [
      { label: 'Many times a day (Typical)', score: 0 },
      { label: 'A few times a day (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'Less than once a week (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a6',
    code: 'A6',
    title: 'Following Gaze',
    question: 'Does your child follow where you are looking?',
    options: [
      { label: 'Many times a day (Typical)', score: 0 },
      { label: 'A few times a day (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'Less than once a week (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a7',
    code: 'A7',
    title: 'Comforting Others',
    question: 'If you or someone else is visibly upset, does your child show signs of wanting to comfort them?',
    options: [
      { label: 'Always (Typical)', score: 0 },
      { label: 'Usually (Typical)', score: 0 },
      { label: 'Sometimes (Indicator)', score: 1 },
      { label: 'Rarely (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a8',
    code: 'A8',
    title: 'First Words / Speech',
    question: 'How would you describe your child’s first words or speech development?',
    options: [
      { label: 'Very typical (Typical)', score: 0 },
      { label: 'Quite typical (Typical)', score: 0 },
      { label: 'Slightly unusual (Indicator)', score: 1 },
      { label: 'Very unusual (Indicator)', score: 1 },
      { label: 'Does not speak yet (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a9',
    code: 'A9',
    title: 'Simple Gestures',
    question: 'Does your child use simple gestures (e.g., wave goodbye, nod, clap)?',
    options: [
      { label: 'Many times a day (Typical)', score: 0 },
      { label: 'A few times a day (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'Less than once a week (Indicator)', score: 1 },
      { label: 'Never (Indicator)', score: 1 },
    ],
  },
  {
    key: 'a10',
    code: 'A10',
    title: 'Aimless Staring (Reverse-Scored Item)',
    question: 'Does your child stare at nothing with no apparent purpose?',
    options: [
      { label: 'Never (Typical)', score: 0 },
      { label: 'Less than once a week (Typical)', score: 0 },
      { label: 'A few times a week (Indicator)', score: 1 },
      { label: 'A few times a day (Indicator)', score: 1 },
      { label: 'Many times a day (Indicator)', score: 1 },
    ],
  },
];

function fmtVal(val: any, unit = ''): string {
  if (val === null || val === undefined || val === '') return 'Unavailable / Not Recorded';
  if (typeof val === 'boolean') return val ? 'Yes' : 'No';
  if (typeof val === 'number') {
    const clean = Number.isInteger(val) ? String(val) : Number(val.toFixed(4)).toString();
    return unit ? `${clean} ${unit}` : clean;
  }
  return unit ? `${String(val)} ${unit}` : String(val);
}

const KvRow: React.FC<{ label: string; value: any; unit?: string }> = ({ label, value, unit }) => (
  <div className="flex items-center justify-between gap-3 py-1.5 border-b border-slate-100 last:border-b-0 text-xs">
    <span className="text-slate-600">{label}</span>
    <span className={`font-semibold text-right ${value === null || value === undefined || value === '' ? 'text-slate-400 italic' : 'text-slate-900'}`}>
      {fmtVal(value, unit)}
    </span>
  </div>
);

export const CombinedScreeningPage: React.FC<CombinedScreeningPageProps> = ({
  onNavigateToPhoto,
  onNavigateToVideoUpload,
  onNavigateToLiveCamera,
  onNavigateToEyeGaze,
}) => {
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [patientMedia, setPatientMedia] = useState<MediaUploadItem[]>([]);
  const [modelAudit, setModelAudit] = useState<ModelAuditItem[]>([]);
  const [report, setReport] = useState<CombinedScreeningReport | null>(null);
  const [activeTab, setActiveTab] = useState<'inputs' | 'report' | 'audit'>('inputs');

  // Questionnaire state (explicit selection required for all 10 items)
  const [answers, setAnswers] = useState<Record<string, 0 | 1 | undefined>>({});
  const [selectedOptIdx, setSelectedOptIdx] = useState<Record<string, number>>({});
  const [ethnicity, setEthnicity] = useState<string>('Others');
  const [jaundice, setJaundice] = useState<string>('no');
  const [familyAsd, setFamilyAsd] = useState<string>('no');
  const [respondent, setRespondent] = useState<string>('family member');
  const [notes, setNotes] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('toddler_qchat');

  const [isLoadingReport, setIsLoadingReport] = useState<boolean>(false);
  const [isSubmittingQ, setIsSubmittingQ] = useState<boolean>(false);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  useEffect(() => {
    api.getCombinedModelAudit().then(setModelAudit).catch(() => setModelAudit([]));
  }, []);

  const isConsented = selectedPatient?.consent_status === 'granted';
  const canAccessCombined = Boolean(
    selectedPatient &&
      selectedPatient.consent_status !== 'withdrawn' &&
      (isConsented || selectedPatient.is_synthetic)
  );
  const eligibleModels = modelAudit.filter((m) => m.eligible_for_screening_support);

  const refreshParticipantContext = async (patient: Patient | null, sessionId?: string) => {
    if (!patient) {
      setPatientMedia([]);
      setReport(null);
      return;
    }
    const allowed = patient.consent_status !== 'withdrawn' && (patient.consent_status === 'granted' || patient.is_synthetic);
    if (!allowed) {
      setPatientMedia([]);
      setReport(null);
      setIsLoadingReport(false);
      return;
    }
    setIsLoadingReport(true);
    setErrorMsg(null);
    try {
      const [mediaList, rep] = await Promise.all([
        api.getPatientMedia(patient.id).catch(() => []),
        api.getCombinedScreeningReport(patient.id, sessionId),
      ]);
      setPatientMedia(mediaList);
      setReport(rep);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to load combined screening data.');
    } finally {
      setIsLoadingReport(false);
    }
  };

  useEffect(() => {
    refreshParticipantContext(selectedPatient);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPatient]);

  const answeredCount = QCHAT_ITEMS.filter((q) => answers[q.key] !== undefined).length;
  const allAnswered = answeredCount === 10;
  const currentQchatScore = QCHAT_ITEMS.reduce((acc, q) => acc + (answers[q.key] ?? 0), 0);

  const handleSubmitQuestionnaire = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || !canAccessCombined) {
      setErrorMsg('Verified guardian consent is required before submitting developmental questionnaires for real participants.');
      return;
    }
    if (!allAnswered) {
      setErrorMsg(`Please answer all 10 Q-CHAT items (${answeredCount}/10 completed). Missing items cannot be guessed.`);
      return;
    }

    setIsSubmittingQ(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      const res = await api.submitCombinedQuestionnaire({
        patient_id: selectedPatient.id,
        a1: answers.a1!,
        a2: answers.a2!,
        a3: answers.a3!,
        a4: answers.a4!,
        a5: answers.a5!,
        a6: answers.a6!,
        a7: answers.a7!,
        a8: answers.a8!,
        a9: answers.a9!,
        a10: answers.a10!,
        ethnicity,
        jaundice,
        family_mem_with_asd: familyAsd,
        who_completed_test: respondent,
        clinical_notes: notes || undefined,
        preferred_model: selectedModel,
      });

      setSuccessMsg(res.scoring_interpretation);
      await refreshParticipantContext(selectedPatient, res.session_id);
      setActiveTab('report');
    } catch (err: any) {
      setErrorMsg(err?.message || 'Questionnaire submission failed.');
    } finally {
      setIsSubmittingQ(false);
    }
  };

  const handleDownloadPdf = async () => {
    if (!selectedPatient) return;
    setIsDownloadingPdf(true);
    setErrorMsg(null);
    try {
      const activeSessionId = report?.eligible_ml_model_output_and_explanation?.session_id;
      const blob = await api.downloadCombinedScreeningPdf(selectedPatient.id, activeSessionId);
      downloadBlobAsFile(blob, `combined_screening_${selectedPatient.anonymized_id}.pdf`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'PDF download failed.');
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  const photoCount = patientMedia.filter((m) => m.media_type === 'image' && m.analysis).length;
  const videoCount = patientMedia.filter(
    (m) =>
      m.media_type === 'video' &&
      m.analysis &&
      !m.original_filename.toLowerCase().startsWith('live_camera_') &&
      !m.original_filename.toLowerCase().startsWith('live_assessment')
  ).length;
  const liveCount = patientMedia.filter(
    (m) =>
      m.media_type === 'video' &&
      m.analysis &&
      (m.original_filename.toLowerCase().startsWith('live_camera_') ||
        m.original_filename.toLowerCase().startsWith('live_assessment'))
  ).length;

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-50 border border-teal-200 text-teal-800 text-xs font-bold mb-2">
            <Layers className="w-3.5 h-3.5" />
            <span>COMBINED DEVELOPMENTAL SCREENING SUPPORT (PHASE 5)</span>
          </div>
          <h1 className="text-2xl font-extrabold text-slate-900">
            Combined OpenCV + Questionnaire Screening-Support Report
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Connect existing OpenCV photo/video/live-camera observations alongside the age-gated Q-CHAT-10 questionnaire and audited ML models — kept strictly separate without merged diagnostic probabilities.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleDownloadPdf}
            disabled={!selectedPatient || isDownloadingPdf || !canAccessCombined}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:bg-slate-300 text-white text-xs font-bold shadow-xs"
          >
            <Download className="w-4 h-4" />
            <span>{isDownloadingPdf ? 'Building 11-Section PDF...' : 'Download Combined PDF'}</span>
          </button>
        </div>
      </div>

      {/* Mandatory Safeguard Disclaimer */}
      <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 flex items-start gap-3 text-xs text-amber-950">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Mandatory Safeguard:</strong> {PHASE5_DISCLAIMER}
        </div>
      </div>

      <ParticipantConsentBar
        selectedPatientId={selectedPatient?.id || ''}
        onSelectPatient={(p) => {
          setSelectedPatient(p);
          setSuccessMsg(null);
          setErrorMsg(null);
        }}
      />

      {/* Sub-navigation tabs */}
      <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-2">
        <button
          type="button"
          onClick={() => setActiveTab('inputs')}
          className={`px-4 py-2 rounded-xl text-xs font-bold transition-colors ${
            activeTab === 'inputs'
              ? 'bg-slate-900 text-white'
              : 'bg-white border border-slate-200 text-slate-700 hover:bg-slate-100'
          }`}
        >
          1. Connected CV + Developmental Questionnaire
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('report')}
          className={`px-4 py-2 rounded-xl text-xs font-bold transition-colors ${
            activeTab === 'report'
              ? 'bg-teal-600 text-white'
              : 'bg-white border border-slate-200 text-slate-700 hover:bg-slate-100'
          }`}
        >
          2. 11-Section Combined Report
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('audit')}
          className={`px-4 py-2 rounded-xl text-xs font-bold transition-colors ${
            activeTab === 'audit'
              ? 'bg-indigo-600 text-white'
              : 'bg-white border border-slate-200 text-slate-700 hover:bg-slate-100'
          }`}
        >
          3. ML Model Audit & Eligibility ({eligibleModels.length} Eligible)
        </button>
      </div>

      {errorMsg && (
        <div className="p-3.5 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs font-medium">
          {errorMsg}
        </div>
      )}

      {successMsg && (
        <div className="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs font-medium flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-700" />
          <span>{successMsg}</span>
        </div>
      )}

      {/* TAB 1: INPUTS (CONNECTED CV SUMMARY + Q-CHAT-10 QUESTIONNAIRE) */}
      {activeTab === 'inputs' && (
        <div className="space-y-6">
          {/* Connected OpenCV Observations Card */}
          <Card>
            <CardHeader>
              <CardTitle className="text-base">
                Connected OpenCV Observations for Participant ({selectedPatient?.anonymized_id || 'None Selected'})
              </CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 flex flex-col justify-between gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Camera className="w-4 h-4 text-teal-600" /> Photo Analysis
                  </span>
                  <Badge variant={photoCount > 0 ? 'success' : 'outline'}>{photoCount} Analyzed</Badge>
                </div>
                <p className="text-[11px] text-slate-600">
                  Static quality & Pose/Hand/Iris landmarks (no temporal velocity or diagnosis).
                </p>
                <button
                  type="button"
                  onClick={onNavigateToPhoto}
                  className="text-xs font-bold text-teal-700 inline-flex items-center gap-1"
                >
                  Open Photo Studio <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 flex flex-col justify-between gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Film className="w-4 h-4 text-indigo-600" /> Uploaded Video
                  </span>
                  <Badge variant={videoCount > 0 ? 'success' : 'outline'}>{videoCount} Analyzed</Badge>
                </div>
                <p className="text-[11px] text-slate-600">
                  Temporal Pose, Hand trajectories, Eye/Iris gaze dynamics & YOLO11n tracks.
                </p>
                <button
                  type="button"
                  onClick={onNavigateToVideoUpload}
                  className="text-xs font-bold text-indigo-700 inline-flex items-center gap-1"
                >
                  Open Video Studio <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 flex flex-col justify-between gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Video className="w-4 h-4 text-emerald-600" /> Live Camera Capture
                  </span>
                  <Badge variant={liveCount > 0 ? 'success' : 'outline'}>{liveCount} Analyzed</Badge>
                </div>
                <p className="text-[11px] text-slate-600">
                  Recorded directly in-browser via WebRTC and processed by OpenCV Phase 1–3.
                </p>
                <button
                  type="button"
                  onClick={onNavigateToLiveCamera}
                  className="text-xs font-bold text-emerald-700 inline-flex items-center gap-1"
                >
                  Open Live Camera <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 flex flex-col justify-between gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                    <Eye className="w-4 h-4 text-cyan-600" /> Eye-Gaze Detection
                  </span>
                  <Badge variant={report?.eye_gaze_and_head_motion_measurements?.available ? 'success' : 'outline'}>
                    {report?.eye_gaze_and_head_motion_measurements?.available ? 'Available' : 'None'}
                  </Badge>
                </div>
                <p className="text-[11px] text-slate-600">
                  MediaPipe Face Landmarker eye/iris coordinates, relative gaze ratios & shifts.
                </p>
                <button
                  type="button"
                  onClick={onNavigateToEyeGaze}
                  className="text-xs font-bold text-cyan-700 inline-flex items-center gap-1"
                >
                  Open Eye-Gaze Studio <ArrowRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </CardContent>
          </Card>

          {/* Developmental Questionnaire Form */}
          <Card>
            <CardHeader>
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base flex items-center gap-2">
                    <ClipboardList className="w-4 h-4 text-teal-600" />
                    <span>Q-CHAT-10 Caregiver Screening Questionnaire (Age-Gated)</span>
                  </CardTitle>
                  <p className="text-xs text-slate-500 mt-0.5">
                    All 10 items must be answered explicitly ({answeredCount}/10 completed). Standard screening cutoff &gt;= 4 indicates follow-up discussion, not diagnosis.
                  </p>
                </div>
                <Badge variant={allAnswered ? 'success' : 'warning'}>
                  Score Preview: {currentQchatScore} / 10 ({answeredCount}/10 answered)
                </Badge>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 mt-3 pt-2 border-t border-slate-100">
                <span className="text-[11px] font-bold text-purple-800 mr-1">
                  Dev Synthetic Test Cases (is_synthetic=true):
                </span>
                {[
                  { id: 'inf8', label: 'SYNTHETIC 8m (Obs-Only)', age: 8, sex: 'female', vals: [1, 1, 1, 1, 0, 0, 0, 0, 0, 0] as const },
                  { id: 'tod24l', label: 'SYNTHETIC 24m (Low 1/10)', age: 24, sex: 'male', vals: [0, 0, 0, 0, 0, 0, 0, 0, 0, 1] as const },
                  { id: 'tod30h', label: 'SYNTHETIC 30m (Elevated 8/10)', age: 30, sex: 'male', vals: [1, 1, 1, 1, 1, 1, 1, 1, 0, 0] as const },
                  { id: 'ch42', label: 'SYNTHETIC 42m (>36m Gate)', age: 42, sex: 'female', vals: [1, 1, 0, 1, 0, 1, 0, 1, 0, 0] as const },
                ].map((tc) => (
                  <button
                    key={tc.id}
                    type="button"
                    onClick={async () => {
                      setErrorMsg(null);
                      setSuccessMsg(null);
                      try {
                        const synPat = await api.createSyntheticTestParticipant({
                          age_months: tc.age,
                          biological_sex: tc.sex,
                          label: tc.label,
                        });
                        setSelectedPatient(synPat);
                        const nextAns: Record<string, 0 | 1> = {};
                        const nextIdx: Record<string, number> = {};
                        QCHAT_ITEMS.forEach((item, i) => {
                          const s = tc.vals[i];
                          nextAns[item.key] = s;
                          nextIdx[item.key] = s === 1 ? 3 : 0;
                        });
                        setAnswers(nextAns);
                        setSelectedOptIdx(nextIdx);
                        setNotes(`SYNTHETIC TEST DATA — Artificial case (${tc.label}). Not a clinical assessment.`);
                        setSuccessMsg(`Loaded ${tc.label} using isolated synthetic profile ${synPat.anonymized_id}. Click Save to run.`);
                      } catch (err: any) {
                        setErrorMsg(err?.message || 'Unable to create synthetic questionnaire test case.');
                      }
                    }}
                    className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-purple-50 hover:bg-purple-100 text-purple-800 border border-purple-200"
                  >
                    {tc.label}
                  </button>
                ))}
              </div>
            </CardHeader>

            <CardContent>
              <form onSubmit={handleSubmitQuestionnaire} className="space-y-5">
                {selectedPatient && selectedPatient.age_months < 12 && (
                  <div className="p-3 rounded-xl bg-sky-50 border border-sky-200 text-xs text-sky-900">
                    <strong>Observation-Only Age Mode ({selectedPatient.age_months}m):</strong> Because the child is under 12 months, questionnaire answers are recorded descriptively only — screening cutoffs and ML predictions are withheld.
                  </div>
                )}
                {selectedPatient && selectedPatient.age_months > 36 && (
                  <div className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900">
                    <strong>Outside Toddler Model Range ({selectedPatient.age_months}m):</strong> Toddler ML models apply strictly to 12–36 months; predictions will remain suspended.
                  </div>
                )}

                <div className="space-y-4">
                  {QCHAT_ITEMS.map((item) => (
                    <div key={item.key} className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-teal-100 text-teal-800 mr-2">
                            {item.code}
                          </span>
                          <span className="text-sm font-bold text-slate-900">{item.title}</span>
                          <p className="text-xs text-slate-600 mt-0.5">{item.question}</p>
                        </div>
                        {answers[item.key] !== undefined && (
                          <Badge variant={answers[item.key] === 1 ? 'warning' : 'success'}>
                            {answers[item.key] === 1 ? 'Indicator (1)' : 'Typical (0)'}
                          </Badge>
                        )}
                      </div>

                      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                        {item.options.map((opt, idx) => {
                          const picked = selectedOptIdx[item.key] === idx;
                          return (
                            <button
                              key={idx}
                              type="button"
                              onClick={() => {
                                setSelectedOptIdx((prev) => ({ ...prev, [item.key]: idx }));
                                setAnswers((prev) => ({ ...prev, [item.key]: opt.score }));
                              }}
                              className={`p-2 rounded-lg border text-xs font-medium transition-colors ${
                                picked && opt.score === 1
                                  ? 'bg-amber-600 text-white border-amber-600'
                                  : picked && opt.score === 0
                                  ? 'bg-teal-600 text-white border-teal-600'
                                  : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
                              }`}
                            >
                              {opt.label.split('(')[0].trim()}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Demographics & Audited Model Choice */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-3 pt-2 border-t border-slate-200">
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Audited Questionnaire Model (12–36m)
                    </label>
                    <select
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                    >
                      <option value="toddler_qchat">Toddler Q-CHAT Ensemble (Recommended)</option>
                      <option value="catboost">CatBoost Research (Paper 1)</option>
                      <option value="random_forest">Random Forest Research (Paper 2)</option>
                      <option value="lasso_logistic">LASSO Logistic (Paper 2)</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Neonatal Jaundice
                    </label>
                    <select
                      value={jaundice}
                      onChange={(e) => setJaundice(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                    >
                      <option value="no">No</option>
                      <option value="yes">Yes</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Family ASD History
                    </label>
                    <select
                      value={familyAsd}
                      onChange={(e) => setFamilyAsd(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                    >
                      <option value="no">No</option>
                      <option value="yes">Yes</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Respondent
                    </label>
                    <select
                      value={respondent}
                      onChange={(e) => setRespondent(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                    >
                      <option value="family member">Parent / Family Member</option>
                      <option value="Health Care Professional">Healthcare Professional</option>
                      <option value="Others">Educator / Other</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Ethnicity (Q-CHAT Dataset Field)
                    </label>
                    <select
                      value={ethnicity}
                      onChange={(e) => setEthnicity(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                    >
                      <option value="Others">Others</option>
                      <option value="White European">White European</option>
                      <option value="middle eastern">Middle Eastern</option>
                      <option value="asian">Asian</option>
                      <option value="south asian">South Asian</option>
                      <option value="black">Black</option>
                      <option value="Hispanic">Hispanic</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                      Caregiver / Clinical Notes (Optional)
                    </label>
                    <input
                      type="text"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-2"
                      placeholder="Descriptive context..."
                    />
                  </div>
                </div>

                <div className="flex justify-end">
                  <button
                    type="submit"
                    disabled={!canAccessCombined || !allAnswered || isSubmittingQ}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:bg-slate-300 text-white text-xs font-bold"
                  >
                    {isSubmittingQ && <RotateCw className="w-4 h-4 animate-spin" />}
                    <span>Save Questionnaire & Generate Combined Report</span>
                  </button>
                </div>
              </form>
            </CardContent>
          </Card>
        </div>
      )}

      {/* TAB 2: 11-SECTION COMBINED SCREENING-SUPPORT REPORT */}
      {activeTab === 'report' && (
        <div className="space-y-5">
          {isLoadingReport ? (
            <Card>
              <CardContent className="py-12 text-center text-xs text-slate-500">
                Assembling 11-section Combined Screening-Support Report...
              </CardContent>
            </Card>
          ) : !report ? (
            <Card>
              <CardContent className="py-12 text-center text-xs text-slate-500">
                Select or create a consented participant above to inspect their Combined Screening-Support Report.
              </CardContent>
            </Card>
          ) : (
            <div className="space-y-4">
              {report.child_profile_and_age_eligibility?.is_synthetic && (
                <div className="p-4 rounded-xl bg-purple-50 border-2 border-purple-300 text-purple-950 text-xs flex items-start gap-2.5">
                  <AlertTriangle className="w-5 h-5 text-purple-700 shrink-0 mt-0.5" />
                  <div>
                    <strong className="text-sm block">TEST DATA — NOT A REAL CLINICAL ASSESSMENT</strong>
                    This combined screening-support report uses synthetic developer testing records (
                    <span className="font-mono font-bold">{report.child_profile_and_age_eligibility.anonymized_id}</span>,{' '}
                    <code>is_synthetic=true</code>). Isolated from real research cohorts.
                  </div>
                </div>
              )}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              {/* 1. Child profile and age eligibility */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">1. Child Profile & Age Eligibility</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Participant ID" value={report.child_profile_and_age_eligibility.anonymized_id} />
                  <KvRow label="Age" value={report.child_profile_and_age_eligibility.age_months} unit="months" />
                  <KvRow label="Biological Sex" value={report.child_profile_and_age_eligibility.biological_sex} />
                  <KvRow label="Guardian Consent" value={report.child_profile_and_age_eligibility.consent_status} />
                  <KvRow label="Eligibility Status" value={report.child_profile_and_age_eligibility.eligibility_status} />
                  <p className="text-[11px] text-slate-600 mt-2">{report.child_profile_and_age_eligibility.policy_note}</p>
                </CardContent>
              </Card>

              {/* 2. Photo observations */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">2. Photo Observations (Static OpenCV Only)</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Photos Analyzed" value={`${report.photo_observations.analyzed_count || 0} / ${report.photo_observations.count || 0}`} />
                  <KvRow label="Latest Photo" value={report.photo_observations.latest_filename} />
                  <KvRow label="Quality Score" value={report.photo_observations.quality_score} />
                  <KvRow label="Sharpness / Lighting" value={report.photo_observations.sharpness_laplacian_var !== undefined ? `${report.photo_observations.sharpness_laplacian_var} (${report.photo_observations.lighting_status})` : null} />
                  <KvRow label="Static Pose / Hands / Iris" value={report.photo_observations.available ? `Pose: ${fmtVal(report.photo_observations.pose_detected)} | Hands: ${report.photo_observations.hand_count ?? 0} | Iris: ${fmtVal(report.photo_observations.iris_detected)}` : null} />
                </CardContent>
              </Card>

              {/* 3. Video observations */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">3. Uploaded Video Observations</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Videos Analyzed" value={`${report.video_observations.analyzed_count || 0} / ${report.video_observations.count || 0}`} />
                  <KvRow label="Latest Video" value={report.video_observations.latest_filename} />
                  <KvRow label="Duration / FPS" value={report.video_observations.duration_seconds !== undefined ? `${report.video_observations.duration_seconds}s @ ${report.video_observations.fps} FPS` : null} />
                  <KvRow label="Quality Score" value={report.video_observations.quality_score} />
                  <KvRow label="Object Categories" value={(report.video_observations.object_categories_detected || []).join(', ') || null} />
                </CardContent>
              </Card>

              {/* 4. Live-camera observations */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">4. Live-Camera Observations</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Live Captures Analyzed" value={`${report.live_camera_observations.analyzed_count || 0} / ${report.live_camera_observations.count || 0}`} />
                  <KvRow label="Latest Live Clip" value={report.live_camera_observations.latest_filename} />
                  <KvRow label="Duration" value={report.live_camera_observations.duration_seconds} unit="s" />
                  <KvRow label="Quality Score" value={report.live_camera_observations.quality_score} />
                </CardContent>
              </Card>

              {/* 5. Pose and hand measurements */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">5. Pose & Hand Measurements</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Source" value={report.pose_and_hand_measurements.source} />
                  <KvRow label="Pose Coverage" value={report.pose_and_hand_measurements.pose_coverage_percent} unit="%" />
                  <KvRow label="Mean Pose Speed" value={report.pose_and_hand_measurements.mean_pose_speed} unit="norm/s" />
                  <KvRow label="Active Pose Duration" value={report.pose_and_hand_measurements.pose_active_movement_duration_sec} unit="s" />
                  <KvRow label="Total Hands / Frequency" value={report.pose_and_hand_measurements.hand_movement_frequency_hz !== undefined ? `${report.pose_and_hand_measurements.total_hands_detected ?? report.pose_and_hand_measurements.hand_count ?? 0} hands / ${fmtVal(report.pose_and_hand_measurements.hand_movement_frequency_hz, 'Hz')}` : null} />
                </CardContent>
              </Card>

              {/* 6. Eye-gaze and head-motion measurements */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">6. Eye-Gaze & Head-Motion Measurements</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Source" value={report.eye_gaze_and_head_motion_measurements.source} />
                  <KvRow label="Face / Iris Coverage" value={report.eye_gaze_and_head_motion_measurements.face_detection_coverage_percent !== undefined ? `${report.eye_gaze_and_head_motion_measurements.face_detection_coverage_percent}% / ${report.eye_gaze_and_head_motion_measurements.iris_detection_coverage_percent}%` : null} />
                  <KvRow label="Gaze Ratios (H / V)" value={report.eye_gaze_and_head_motion_measurements.mean_horizontal_gaze_ratio ?? report.eye_gaze_and_head_motion_measurements.binocular_horizontal_ratio} />
                  <KvRow label="Gaze Velocity" value={report.eye_gaze_and_head_motion_measurements.mean_gaze_velocity_per_sec} unit="norm/s" />
                  <KvRow label="Head Angular Speed" value={report.eye_gaze_and_head_motion_measurements.mean_head_angular_speed_deg_per_sec} unit="deg/s" />
                  <p className="text-[11px] text-slate-500 mt-2">
                    {report.eye_gaze_and_head_motion_measurements.safeguard_note || 'Non-infrared webcam measurements; zero diagnostic claims.'}
                  </p>
                </CardContent>
              </Card>

              {/* 7. Temporal movement features */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">7. Temporal Movement Features</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Temporal Features Available" value={report.temporal_movement_features.available} />
                  <KvRow label="Sampling FPS" value={report.temporal_movement_features.effective_sampling_fps} />
                  <KvRow label="Sampling Status" value={report.temporal_movement_features.sampling_quality_status} />
                  <KvRow label="Domain Completeness" value={report.temporal_movement_features.overall_feature_completeness_percent} unit="%" />
                  <KvRow label="Object Track Continuity" value={report.temporal_movement_features.mean_object_track_continuity_ratio} />
                </CardContent>
              </Card>

              {/* 8. Developmental questionnaire results */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">8. Developmental Questionnaire Results (Q-CHAT-10)</CardTitle>
                </CardHeader>
                <CardContent>
                  <KvRow label="Submitted" value={report.developmental_questionnaire_results.available} />
                  <KvRow label="Total Q-CHAT-10 Score" value={report.developmental_questionnaire_results.qchat_total_score !== undefined && report.developmental_questionnaire_results.qchat_total_score !== null ? `${report.developmental_questionnaire_results.qchat_total_score} / 10` : null} />
                  <KvRow label="Cutoff (>= 4) Exceeded" value={report.developmental_questionnaire_results.qchat_threshold_exceeded} />
                  <KvRow label="Clinical Diagnosis Issued" value={false} />
                  <p className="text-[11px] text-slate-600 mt-2">
                    {report.developmental_questionnaire_results.interpretation_note || report.developmental_questionnaire_results.note}
                  </p>
                </CardContent>
              </Card>

              {/* 9. Eligible ML model output and explanation */}
              <Card className="lg:col-span-2">
                <CardHeader>
                  <CardTitle className="text-sm flex items-center justify-between">
                    <span>9. Eligible ML Model Output & Explanation (Strictly Questionnaire Only — Separate from CV)</span>
                    <Badge variant="outline">Visual Features Merged: NO</Badge>
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-3">
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                      <span className="text-[11px] font-bold text-slate-500 uppercase">Model Used</span>
                      <p className="text-xs font-bold text-slate-900 mt-0.5">
                        {report.eligible_ml_model_output_and_explanation.model_version || 'Not Run'}
                      </p>
                    </div>
                    <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                      <span className="text-[11px] font-bold text-slate-500 uppercase">Questionnaire-Derived Score</span>
                      <p className="text-xs font-bold text-slate-900 mt-0.5">
                        {fmtVal(report.eligible_ml_model_output_and_explanation.predicted_probability)} ({report.eligible_ml_model_output_and_explanation.risk_tier || 'Suspended'})
                      </p>
                    </div>
                    <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                      <span className="text-[11px] font-bold text-slate-500 uppercase">Age & Model Eligibility</span>
                      <p className="text-xs font-bold text-slate-900 mt-0.5">
                        Age: {fmtVal(report.eligible_ml_model_output_and_explanation.age_eligible)} • Model: {fmtVal(report.eligible_ml_model_output_and_explanation.model_eligible)}
                      </p>
                    </div>
                  </div>
                  {report.eligible_ml_model_output_and_explanation.explanation?.summary_narrative && (
                    <p className="text-xs text-slate-700 bg-indigo-50/60 border border-indigo-200 p-3 rounded-xl">
                      <strong>Explanation ({report.eligible_ml_model_output_and_explanation.explanation.method}):</strong>{' '}
                      {report.eligible_ml_model_output_and_explanation.explanation.summary_narrative}
                    </p>
                  )}
                  <p className="text-[11px] text-amber-800">
                    {report.eligible_ml_model_output_and_explanation.target_provenance_warning}
                  </p>
                </CardContent>
              </Card>

              {/* 10. Missing data and uncertainty */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-600" />
                    <span>10. Missing Data & Uncertainty</span>
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-xs text-slate-700">
                  <div>
                    <strong>Missing Modalities:</strong>{' '}
                    {(report.missing_data_and_uncertainty.missing_modalities || []).length > 0
                      ? report.missing_data_and_uncertainty.missing_modalities.join(', ')
                      : 'None'}
                  </div>
                  <ul className="list-disc pl-4 space-y-1 text-[11px] text-slate-600">
                    {(report.missing_data_and_uncertainty.uncertainties_and_limitations || []).map((u: string, i: number) => (
                      <li key={i}>{u}</li>
                    ))}
                  </ul>
                </CardContent>
              </Card>

              {/* 11. Professional follow-up information */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm">11. Professional Follow-Up Information</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-xs text-slate-700">
                  <p className="leading-relaxed">
                    {report.professional_follow_up_information.guidance}
                  </p>
                  <div className="p-2.5 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 font-medium text-[11px]">
                    {report.mandatory_disclaimer}
                  </div>
                </CardContent>
              </Card>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: ML MODEL AUDIT TABLE */}
      {activeTab === 'audit' && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              <Cpu className="w-4 h-4 text-indigo-600" />
              <span>Phase 5 Repository ML Model Audit & Eligibility</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {modelAudit.map((m) => (
              <div
                key={m.model_key}
                className={`p-4 rounded-xl border ${
                  m.eligible_for_screening_support
                    ? 'bg-emerald-50/40 border-emerald-200'
                    : 'bg-slate-50 border-slate-200'
                } space-y-1.5`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-sm font-bold text-slate-900">{m.model_name}</h4>
                  <Badge variant={m.eligible_for_screening_support ? 'success' : 'warning'}>
                    {m.eligibility_status}
                  </Badge>
                </div>
                <p className="text-xs text-slate-700">
                  <strong>Scope:</strong> {m.scope} • <strong>Dataset:</strong> {m.training_dataset}
                </p>
                <p className="text-[11px] text-slate-600">
                  <strong>Validation & Target Note:</strong> {m.target_definition_warning} ({m.external_validation})
                </p>
              </div>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
};
