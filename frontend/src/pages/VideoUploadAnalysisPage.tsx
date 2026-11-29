import React, { useEffect, useState } from 'react';
import { Video, Upload, RotateCw, AlertCircle, ShieldAlert } from 'lucide-react';
import { api } from '../services/api';
import { MediaUploadItem, Patient } from '../types';
import { ParticipantConsentBar } from '../components/vision/ParticipantConsentBar';
import { ObservationReportView, MANDATORY_DISCLAIMER } from '../components/vision/ObservationReportView';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';

interface VideoUploadAnalysisPageProps {
  onNavigateToLiveCamera?: () => void;
}

const MAX_VIDEO_BYTES = 100 * 1024 * 1024;
const ALLOWED_EXTS = ['.mp4', '.mov', '.avi', '.webm', '.mkv'];

export const VideoUploadAnalysisPage: React.FC<VideoUploadAnalysisPageProps> = ({
  onNavigateToLiveCamera,
}) => {
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [taskContext, setTaskContext] = useState<string>('structured_joint_attention');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [clientDurationSec, setClientDurationSec] = useState<number | null>(null);
  const [trainingAuthorized, setTrainingAuthorized] = useState<boolean>(false);

  const [statusStep, setStatusStep] = useState<string | null>(null);
  const [progressPct, setProgressPct] = useState<number>(0);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [analyzedMedia, setAnalyzedMedia] = useState<MediaUploadItem | null>(null);
  const [recentVideos, setRecentVideos] = useState<MediaUploadItem[]>([]);

  useEffect(() => {
    if (!selectedPatient) {
      setRecentVideos([]);
      return;
    }
    api.getPatientMedia(selectedPatient.id)
      .then((list) => setRecentVideos(list.filter((m) => m.media_type === 'video')))
      .catch(() => setRecentVideos([]));
  }, [selectedPatient]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setErrorMsg(null);
    setClientDurationSec(null);
    const file = e.target.files?.[0];
    if (!file) return;

    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      setErrorMsg('Unsupported video format. Allowed: .mp4, .mov, .avi, .webm, .mkv.');
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      setErrorMsg('Video file exceeds the 100 MB upload limit.');
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);

    // Lightweight browser duration hint (server OpenCV enforces authoritative validation)
    const objUrl = URL.createObjectURL(file);
    const probe = document.createElement('video');
    probe.preload = 'metadata';
    probe.onloadedmetadata = () => {
      if (Number.isFinite(probe.duration)) {
        setClientDurationSec(Number(probe.duration.toFixed(1)));
      }
      URL.revokeObjectURL(objUrl);
    };
    probe.onerror = () => URL.revokeObjectURL(objUrl);
    probe.src = objUrl;
  };

  const handleAnalyzeVideo = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || selectedPatient.consent_status !== 'granted') {
      setErrorMsg('Verified guardian consent is required before uploading or analyzing video.');
      return;
    }
    if (!selectedFile) {
      setErrorMsg('Please choose a video file (.mp4, .mov, .avi, .webm, .mkv).');
      return;
    }

    setIsProcessing(true);
    setErrorMsg(null);
    try {
      setProgressPct(25);
      setStatusStep('Phase 1: Uploading & running OpenCV container/frame validation...');
      const fd = new FormData();
      fd.append('patient_id', selectedPatient.id);
      fd.append('file', selectedFile);
      fd.append('media_type', 'video');
      fd.append('task_context', taskContext);
      fd.append('media_training_authorized', String(trainingAuthorized));
      const uploaded = await api.uploadMedia(fd);

      setProgressPct(65);
      setStatusStep('Phase 2 & 3: Extracting Pose, Hand, Eye/Iris, YOLO11n tracks & Temporal Features...');
      await api.analyzeMedia(uploaded.id, {
        task_context: taskContext,
        extract_repetitive_patterns: true,
        measure_gaze_orientation: true,
        observe_joint_attention: true,
      });

      setProgressPct(95);
      setStatusStep('Saving verified observation report to database...');
      const detail = await api.getMediaDetails(uploaded.id);
      setAnalyzedMedia(detail);

      const list = await api.getPatientMedia(selectedPatient.id);
      setRecentVideos(list.filter((m) => m.media_type === 'video'));
      setProgressPct(100);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Video validation or OpenCV pipeline failed.');
    } finally {
      setIsProcessing(false);
      setStatusStep(null);
    }
  };

  const handleSelectSavedVideo = async (item: MediaUploadItem) => {
    setErrorMsg(null);
    try {
      const detail = await api.getMediaDetails(item.id);
      if (!detail.analysis) {
        setIsProcessing(true);
        setStatusStep('Running OpenCV Phase 1–3 pipeline on saved video...');
        await api.analyzeMedia(item.id, { task_context: item.task_context });
        const refreshed = await api.getMediaDetails(item.id);
        setAnalyzedMedia(refreshed);
      } else {
        setAnalyzedMedia(detail);
      }
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to load video observation report.');
    } finally {
      setIsProcessing(false);
      setStatusStep(null);
    }
  };

  const isConsentGranted = selectedPatient?.consent_status === 'granted';

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-50 border border-indigo-200 text-indigo-800 text-xs font-bold mb-2">
            <Video className="w-3.5 h-3.5" />
            <span>B. VIDEO ANALYSIS (OPENCV PHASE 1 → PHASE 3 PIPELINE)</span>
          </div>
          <h1 className="text-2xl font-extrabold text-slate-900">
            Recorded Video Behavioral Observation Pipeline
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Upload a child activity clip (3–600s, max 100 MB) to run OpenCV validation, MediaPipe Pose/Hand/Face-Iris tracking, YOLO11n object tracking, and temporal feature extraction.
          </p>
        </div>

        {onNavigateToLiveCamera && (
          <button
            type="button"
            onClick={onNavigateToLiveCamera}
            className="text-xs font-semibold px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 shrink-0"
          >
            Prefer Live Recording? Open Live Camera
          </button>
        )}
      </div>

      <div className="p-3.5 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Observation Safeguard:</strong> {MANDATORY_DISCLAIMER}
        </div>
      </div>

      <ParticipantConsentBar
        selectedPatientId={selectedPatient?.id || ''}
        onSelectPatient={(p) => {
          setSelectedPatient(p);
          setAnalyzedMedia(null);
        }}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base flex items-center gap-2">
                <Upload className="w-4 h-4 text-indigo-600" />
                <span>Upload Recorded Video</span>
              </CardTitle>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleAnalyzeVideo} className="space-y-4">
                <div>
                  <label className="text-xs font-semibold text-slate-700 block mb-1.5">
                    Observation Protocol Context
                  </label>
                  <select
                    value={taskContext}
                    onChange={(e) => setTaskContext(e.target.value)}
                    className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-slate-800"
                  >
                    <option value="structured_joint_attention">Structured Joint Attention</option>
                    <option value="toy_play">Interactive Toy & Object Play</option>
                    <option value="free_movement">Gross Motor & Postural Movement</option>
                    <option value="classroom_station">Classroom Activity Station</option>
                  </select>
                </div>

                <div>
                  <label className="text-xs font-semibold text-slate-700 block mb-1.5">
                    Video File (.mp4, .mov, .avi, .webm, .mkv • 3–600s • max 100 MB)
                  </label>
                  <input
                    type="file"
                    accept="video/mp4,video/quicktime,video/x-msvideo,video/webm,video/x-matroska,.mp4,.mov,.avi,.webm,.mkv"
                    onChange={handleFileChange}
                    className="w-full text-xs text-slate-600 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100 cursor-pointer border border-slate-200 rounded-lg p-1 bg-slate-50"
                  />
                  <div className="mt-2">
                    <button
                      type="button"
                      onClick={async () => {
                        setErrorMsg(null);
                        try {
                          const f = await api.fetchSampleDevMediaFile('video', 'dev_sample_movement.mp4', 'video/mp4');
                          setSelectedFile(f);
                          setClientDurationSec(4.0);
                        } catch (err: any) {
                          setErrorMsg(err?.message || 'Unable to load sample movement video.');
                        }
                      }}
                      className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-purple-50 hover:bg-purple-100 text-purple-800 border border-purple-200"
                    >
                      Load Sample Dev Movement Video (4.0s MP4)
                    </button>
                  </div>
                  {selectedFile && (
                    <div className="mt-1.5 text-[11px] text-slate-600 space-y-0.5">
                      <p>
                        File: <strong>{selectedFile.name}</strong> ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
                      </p>
                      {clientDurationSec !== null && (
                        <p className={clientDurationSec < 3 || clientDurationSec > 600 ? 'text-rose-600 font-semibold' : ''}>
                          Estimated Duration: {clientDurationSec}s (required 3s–600s)
                        </p>
                      )}
                    </div>
                  )}
                </div>

                <label className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer text-xs">
                  <input
                    type="checkbox"
                    checked={trainingAuthorized}
                    onChange={(e) => setTrainingAuthorized(e.target.checked)}
                    className="mt-0.5 rounded text-indigo-600"
                  />
                  <span className="text-slate-600 leading-tight">
                    <strong className="text-slate-800 block">Optional ML Training Authorization</strong>
                    Disabled by default; media stays private and excluded from training unless checked.
                  </span>
                </label>

                {errorMsg && (
                  <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{errorMsg}</span>
                  </div>
                )}

                {statusStep && (
                  <div className="p-3 rounded-xl bg-indigo-50 border border-indigo-200 text-indigo-900 text-xs space-y-2">
                    <div className="flex items-center gap-2 font-semibold">
                      <RotateCw className="w-4 h-4 animate-spin shrink-0" />
                      <span>{statusStep}</span>
                    </div>
                    <div className="w-full h-2 bg-indigo-200 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-indigo-600 transition-all"
                        style={{ width: `${progressPct}%` }}
                      />
                    </div>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={!selectedFile || !isConsentGranted || isProcessing}
                  className="w-full py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white text-xs font-bold shadow-xs transition-colors"
                >
                  {isProcessing ? 'Processing Video...' : 'Upload & Run Full OpenCV Analysis'}
                </button>
              </form>
            </CardContent>
          </Card>

          {recentVideos.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Saved Videos for Participant</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {recentVideos.slice(0, 6).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectSavedVideo(item)}
                    className={`w-full text-left p-2.5 rounded-xl border text-xs transition-colors flex items-center justify-between ${
                      analyzedMedia?.id === item.id
                        ? 'bg-indigo-50 border-indigo-300 text-indigo-900'
                        : 'bg-slate-50 border-slate-200 hover:bg-slate-100 text-slate-700'
                    }`}
                  >
                    <span className="font-semibold truncate pr-2">{item.original_filename}</span>
                    <span className="text-[11px] text-slate-500 shrink-0">
                      {item.duration_seconds ? `${item.duration_seconds.toFixed(1)}s` : 'Analyze'}
                    </span>
                  </button>
                ))}
              </CardContent>
            </Card>
          )}
        </div>

        <div className="lg:col-span-8">
          {analyzedMedia ? (
            <ObservationReportView media={analyzedMedia} patient={selectedPatient} />
          ) : (
            <Card className="h-full min-h-[380px] flex items-center justify-center">
              <CardContent className="text-center max-w-md space-y-3 py-12">
                <Video className="w-10 h-10 text-indigo-500 mx-auto" />
                <h3 className="text-base font-bold text-slate-900">
                  Unified OpenCV Video Pipeline Ready
                </h3>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Upload a validated video clip to extract 33-point Pose kinematics, 21-point Hand trajectories & frequency, Face/Eye/Iris gaze dynamics, YOLO11n person & object tracks, missing-data reporting, and downloadable PDF output.
                </p>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
