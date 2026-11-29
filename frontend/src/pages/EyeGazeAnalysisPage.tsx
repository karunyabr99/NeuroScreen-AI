import React, { useEffect, useRef, useState } from 'react';
import {
  Eye,
  Upload,
  Camera,
  Video,
  RotateCw,
  AlertTriangle,
  ShieldAlert,
  Download,
  Play,
  Square,
} from 'lucide-react';
import { api } from '../services/api';
import { LiveFrameProbeResponse, MediaUploadItem, Patient } from '../types';
import { ParticipantConsentBar } from '../components/vision/ParticipantConsentBar';
import { drawLandmarkOverlaysOnCanvas } from '../components/vision/landmarkCanvas';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { Badge } from '../components/ui/Badge';
import { downloadBlobAsFile } from '../lib/utils';

type InputMode = 'video' | 'photo' | 'live';

function fmt(val: any, unit = ''): string {
  if (val === null || val === undefined || val === '') return 'Unavailable / Not Detected';
  if (typeof val === 'boolean') return val ? 'Yes' : 'No';
  if (typeof val === 'number') {
    const rounded = Number.isInteger(val) ? String(val) : Number(val.toFixed(4)).toString();
    return unit ? `${rounded} ${unit}` : rounded;
  }
  return unit ? `${String(val)} ${unit}` : String(val);
}

export const EyeGazeAnalysisPage: React.FC = () => {
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [inputMode, setInputMode] = useState<InputMode>('video');
  const [taskContext, setTaskContext] = useState<string>('structured_joint_attention');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewImgUrl, setPreviewImgUrl] = useState<string | null>(null);

  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [statusStep, setStatusStep] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeMedia, setActiveMedia] = useState<MediaUploadItem | null>(null);
  const [patientMediaList, setPatientMediaList] = useState<MediaUploadItem[]>([]);

  // Live eye-gaze tracking state
  const [liveActive, setLiveActive] = useState<boolean>(false);
  const [liveRecording, setLiveRecording] = useState<boolean>(false);
  const [liveProbe, setLiveProbe] = useState<LiveFrameProbeResponse | null>(null);
  const [liveElapsed, setLiveElapsed] = useState<number>(0);

  const photoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerRef = useRef<number | null>(null);
  const probeBusyRef = useRef<boolean>(false);

  const stopLive = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setLiveActive(false);
    setLiveRecording(false);
  };

  useEffect(() => {
    return () => {
      stopLive();
      if (previewImgUrl) URL.revokeObjectURL(previewImgUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadPatientMedia = async (patientId: string) => {
    try {
      const list = await api.getPatientMedia(patientId);
      setPatientMediaList(list);
      const firstAnalyzed = list.find((m) => m.analysis);
      if (firstAnalyzed) {
        const detail = await api.getMediaDetails(firstAnalyzed.id);
        setActiveMedia(detail);
        if (detail.media_type === 'image') {
          const blob = await api.fetchMediaBlob(detail.id);
          setPreviewImgUrl((prev) => {
            if (prev) URL.revokeObjectURL(prev);
            return URL.createObjectURL(blob);
          });
        }
      } else {
        setActiveMedia(null);
      }
    } catch {
      setPatientMediaList([]);
    }
  };

  useEffect(() => {
    if (selectedPatient) {
      loadPatientMedia(selectedPatient.id);
    } else {
      setPatientMediaList([]);
      setActiveMedia(null);
    }
  }, [selectedPatient]);

  // Draw Eye & Iris landmarks on photo canvas when an image observation is active
  useEffect(() => {
    if (!previewImgUrl || !activeMedia?.analysis || activeMedia.media_type !== 'image' || !photoCanvasRef.current) {
      return;
    }
    const overlays = activeMedia.analysis.image_quality_and_context?.landmark_overlays;
    if (!overlays) return;

    const canvas = photoCanvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
      drawLandmarkOverlaysOnCanvas(ctx, canvas.width, canvas.height, overlays, {
        showPose: false,
        showHands: false,
        showObjects: false,
        showEyesAndIris: true,
      });
    };
    img.src = previewImgUrl;
  }, [previewImgUrl, activeMedia]);

  // Live Eye & Iris Tracking probe loop
  useEffect(() => {
    if (!liveActive || !selectedPatient || selectedPatient.consent_status !== 'granted') return;

    const interval = window.setInterval(async () => {
      const video = liveVideoRef.current;
      const overlay = liveCanvasRef.current;
      if (!video || !overlay || video.readyState < 2 || probeBusyRef.current) return;
      if (video.videoWidth < 128 || video.videoHeight < 128) return;

      probeBusyRef.current = true;
      try {
        const snap = document.createElement('canvas');
        snap.width = video.videoWidth;
        snap.height = video.videoHeight;
        const sCtx = snap.getContext('2d');
        if (!sCtx) return;
        sCtx.drawImage(video, 0, 0, snap.width, snap.height);

        const blob: Blob | null = await new Promise((resolve) =>
          snap.toBlob((b) => resolve(b), 'image/jpeg', 0.8)
        );
        if (!blob) return;

        const fd = new FormData();
        fd.append('patient_id', selectedPatient.id);
        fd.append('task_context', taskContext);
        fd.append('file', blob, 'gaze_probe.jpg');
        const res = await api.probeLiveFrame(fd);
        setLiveProbe(res);

        overlay.width = snap.width;
        overlay.height = snap.height;
        const oCtx = overlay.getContext('2d');
        if (oCtx) {
          oCtx.clearRect(0, 0, overlay.width, overlay.height);
          drawLandmarkOverlaysOnCanvas(oCtx, overlay.width, overlay.height, res.landmark_overlays, {
            showPose: false,
            showHands: false,
            showObjects: false,
            showEyesAndIris: true,
          });
        }
      } catch {
        // skip transient probe failure
      } finally {
        probeBusyRef.current = false;
      }
    }, 950);

    return () => window.clearInterval(interval);
  }, [liveActive, selectedPatient, taskContext]);

  const isConsentGranted = selectedPatient?.consent_status === 'granted';

  const handleUploadAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || !isConsentGranted) {
      setErrorMsg('Verified guardian consent is required before running eye-gaze tracking.');
      return;
    }
    if (!selectedFile) {
      setErrorMsg(`Please select a ${inputMode === 'photo' ? 'photo' : 'video'} file.`);
      return;
    }

    setIsProcessing(true);
    setErrorMsg(null);
    try {
      setStatusStep(`1/2 Uploading & validating ${inputMode} with OpenCV...`);
      const fd = new FormData();
      fd.append('patient_id', selectedPatient.id);
      fd.append('media_type', inputMode === 'photo' ? 'image' : 'video');
      fd.append('task_context', taskContext);
      fd.append('media_training_authorized', 'false');
      fd.append('file', selectedFile);
      const uploaded = await api.uploadMedia(fd);

      setStatusStep('2/2 Running MediaPipe Face Landmarker eye/iris & gaze dynamics...');
      await api.analyzeMedia(uploaded.id, {
        task_context: taskContext,
        measure_gaze_orientation: true,
      });

      const detail = await api.getMediaDetails(uploaded.id);
      setActiveMedia(detail);
      if (detail.media_type === 'image') {
        const blob = await api.fetchMediaBlob(detail.id);
        setPreviewImgUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(blob);
        });
      }
      await loadPatientMedia(selectedPatient.id);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Eye-gaze analysis failed.');
    } finally {
      setIsProcessing(false);
      setStatusStep(null);
    }
  };

  const handleStartLiveCamera = async () => {
    if (!isConsentGranted) {
      setErrorMsg('Guardian consent required before starting camera eye-gaze tracking.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('Camera capture is not supported in this browser.');
      return;
    }
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (liveVideoRef.current) {
        liveVideoRef.current.srcObject = stream;
        await liveVideoRef.current.play();
      }
      setLiveActive(true);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to access camera device.');
    }
  };

  const handleRecordAndAnalyzeLiveGaze = () => {
    if (!streamRef.current || !selectedPatient) return;
    if (liveRecording && recorderRef.current) {
      recorderRef.current.stop();
      setLiveRecording(false);
      return;
    }

    chunksRef.current = [];
    setLiveElapsed(0);
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm';
    const recorder = new MediaRecorder(streamRef.current, { mimeType: mime });
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
    };
    recorder.onstop = async () => {
      if (timerRef.current) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      const blob = new Blob(chunksRef.current, { type: 'video/webm' });
      if (blob.size === 0) return;

      setIsProcessing(true);
      setErrorMsg(null);
      try {
        setStatusStep('Analyzing recorded eye-gaze clip via EyeGazeObservationAnalyzer...');
        const file = new File([blob], `live_camera_gaze_${Date.now()}.webm`, { type: 'video/webm' });
        const fd = new FormData();
        fd.append('patient_id', selectedPatient.id);
        fd.append('media_type', 'video');
        fd.append('task_context', taskContext);
        fd.append('media_training_authorized', 'false');
        fd.append('file', file);
        const uploaded = await api.uploadMedia(fd);
        await api.analyzeMedia(uploaded.id, { task_context: taskContext, measure_gaze_orientation: true });
        const detail = await api.getMediaDetails(uploaded.id);
        setActiveMedia(detail);
        await loadPatientMedia(selectedPatient.id);
      } catch (err: any) {
        setErrorMsg(err?.message || 'Live eye-gaze video analysis failed (record >= 4 seconds).');
      } finally {
        setIsProcessing(false);
        setStatusStep(null);
      }
    };

    recorderRef.current = recorder;
    recorder.start(250);
    setLiveRecording(true);
    const t0 = Date.now();
    timerRef.current = window.setInterval(() => setLiveElapsed(Math.floor((Date.now() - t0) / 1000)), 250);
  };

  const gaze = activeMedia?.analysis?.gaze_measurements || {};
  const iq = activeMedia?.analysis?.image_quality_and_context || {};
  const eyeSummary = gaze.eye_gaze_summary || {};
  const gazeDyn = gaze.temporal_gaze_dynamics || {};
  const missing = gaze.missing_and_confidence || iq.missing_data_summary || {};
  const timeline: any[] = gaze.gaze_timeline || [];
  const headMotion = gaze.head_motion_features || (iq.temporal_features || {}).head_motion_features || {};

  // Build unavailable observation notes strictly from real missing fields
  const unavailableNotes: string[] = [];
  if (activeMedia?.media_type === 'image') {
    unavailableNotes.push('Temporal gaze transitions, fixation windows, and gaze velocity cannot be measured from a single static image.');
  } else if (activeMedia?.media_type === 'video' && !gazeDyn.quality_permits_estimation && gazeDyn.status_reason) {
    unavailableNotes.push(`Temporal fixation & shift dynamics withheld: ${gazeDyn.status_reason}`);
  }
  if ((eyeSummary.iris_detection_coverage_percent === 0) || (activeMedia?.media_type === 'image' && !gaze.iris_detected)) {
    unavailableNotes.push('Iris landmarks were not detected cleanly (occlusion, distance, lighting, or low resolution).');
  }
  unavailableNotes.push('Monocular webcam tracking does NOT equal high-speed clinical infrared eye tracking.');

  const validTimelinePts = timeline.filter(
    (pt) => pt.binocular_horizontal_ratio !== null && pt.binocular_vertical_ratio !== null
  );

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-50 border border-cyan-200 text-cyan-800 text-xs font-bold mb-2">
            <Eye className="w-3.5 h-3.5" />
            <span>4. EYE-GAZE MOVEMENT DETECTION (MEDIAPIPE FACE LANDMARKER + IRIS)</span>
          </div>
          <h1 className="text-2xl font-extrabold text-slate-900">
            Eye-Gaze Movement & Iris Landmark Tracking
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect estimated left/right iris coordinates, relative gaze direction, temporal gaze transitions, head pose, tracking coverage, and missing-landmark uncertainty.
          </p>
        </div>

        {activeMedia && (
          <button
            type="button"
            onClick={async () => {
              const blob = await api.downloadMediaReportPdf(activeMedia.id);
              downloadBlobAsFile(blob, `eyegaze_observation_${activeMedia.id.slice(0, 8)}.pdf`);
            }}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-bold shrink-0"
          >
            <Download className="w-4 h-4" />
            <span>Download Observation PDF</span>
          </button>
        )}
      </div>

      {/* Explicit Eye-Gaze Ethical Notice */}
      <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 flex items-start gap-3 text-xs text-amber-950">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Research-based developmental screening support — not a diagnosis.</strong>{' '}
          Eye-gaze measurements report iris landmark geometry and temporal gaze shifts only. They do{' '}
          <strong>NOT</strong> claim to detect autism, emotion, attention, or social engagement.
        </div>
      </div>

      {selectedPatient?.is_synthetic && (
        <div className="p-3.5 rounded-xl bg-purple-50 border border-purple-300 flex items-start gap-3 text-xs text-purple-950">
          <Eye className="w-5 h-5 text-purple-700 shrink-0 mt-0.5" />
          <div>
            <strong>DEVELOPER / ADULT VOLUNTEER IRIS TEST MODE:</strong>{' '}
            Use Live Gaze with a consenting adult volunteer/developer webcam or upload a sample clip to verify iris coordinates, gaze trajectory changes, and tracking coverage. Live probe frames are transient and never saved to disk.
          </div>
        </div>
      )}

      <ParticipantConsentBar
        selectedPatientId={selectedPatient?.id || ''}
        onSelectPatient={setSelectedPatient}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Input Controls */}
        <div className="lg:col-span-5 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Select Eye-Gaze Input Source</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-3 gap-2">
                <button
                  type="button"
                  onClick={() => { stopLive(); setInputMode('video'); }}
                  className={`py-2 px-2 rounded-xl text-xs font-bold border flex items-center justify-center gap-1.5 ${
                    inputMode === 'video' ? 'bg-cyan-600 text-white border-cyan-600' : 'bg-slate-50 text-slate-700 border-slate-200'
                  }`}
                >
                  <Video className="w-3.5 h-3.5" /> Video
                </button>
                <button
                  type="button"
                  onClick={() => { stopLive(); setInputMode('photo'); }}
                  className={`py-2 px-2 rounded-xl text-xs font-bold border flex items-center justify-center gap-1.5 ${
                    inputMode === 'photo' ? 'bg-cyan-600 text-white border-cyan-600' : 'bg-slate-50 text-slate-700 border-slate-200'
                  }`}
                >
                  <Camera className="w-3.5 h-3.5" /> Photo
                </button>
                <button
                  type="button"
                  onClick={() => setInputMode('live')}
                  className={`py-2 px-2 rounded-xl text-xs font-bold border flex items-center justify-center gap-1.5 ${
                    inputMode === 'live' ? 'bg-cyan-600 text-white border-cyan-600' : 'bg-slate-50 text-slate-700 border-slate-200'
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" /> Live Gaze
                </button>
              </div>

              {inputMode !== 'live' ? (
                <form onSubmit={handleUploadAnalyze} className="space-y-3">
                  <div>
                    <label className="text-xs font-semibold text-slate-700 block mb-1">
                      Protocol Context
                    </label>
                    <select
                      value={taskContext}
                      onChange={(e) => setTaskContext(e.target.value)}
                      className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-3 py-2"
                    >
                      <option value="structured_joint_attention">Structured Joint Attention</option>
                      <option value="toy_play">Visual Toy Engagement</option>
                      <option value="structured_tabletop_assessment">Tabletop Fixation Check</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-xs font-semibold text-slate-700 block mb-1">
                      {inputMode === 'photo' ? 'Upload Child Photo (.jpg, .png, .webp)' : 'Upload Child Video (.mp4, .mov, .webm, .avi, .mkv)'}
                    </label>
                    <input
                      type="file"
                      accept={inputMode === 'photo' ? 'image/jpeg,image/png,image/webp' : 'video/mp4,video/quicktime,video/webm,video/x-msvideo,video/x-matroska'}
                      onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                      className="w-full text-xs border border-slate-200 rounded-lg p-1.5 bg-slate-50"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={!selectedFile || !isConsentGranted || isProcessing}
                    className="w-full py-2.5 px-4 rounded-xl bg-cyan-600 hover:bg-cyan-700 disabled:bg-slate-300 text-white text-xs font-bold flex items-center justify-center gap-2"
                  >
                    <Upload className="w-4 h-4" />
                    <span>{isProcessing ? 'Analyzing Eye/Iris Landmarks...' : 'Run Eye-Gaze Analysis'}</span>
                  </button>
                </form>
              ) : (
                <div className="space-y-3">
                  <div className="relative aspect-video rounded-xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center">
                    <video ref={liveVideoRef} muted playsInline className={`w-full h-full object-cover ${liveActive ? 'block' : 'hidden'}`} />
                    <canvas ref={liveCanvasRef} className={`absolute inset-0 w-full h-full object-cover pointer-events-none ${liveActive ? 'block' : 'hidden'}`} />
                    {!liveActive && <p className="text-xs text-slate-400">Enable camera for real-time Eye/Iris tracking</p>}
                  </div>
                  {liveProbe && liveActive && (
                    <div className="p-2.5 rounded-lg bg-slate-900 text-cyan-200 text-[11px] flex justify-between">
                      <span>Iris Detected: {liveProbe.gaze_measurements.iris_detected ? 'Yes' : 'No'}</span>
                      <span>Gaze Dir: {liveProbe.gaze_measurements.relative_gaze_direction || '—'}</span>
                    </div>
                  )}
                  <div className="flex gap-2">
                    {!liveActive ? (
                      <button
                        type="button"
                        disabled={!isConsentGranted}
                        onClick={handleStartLiveCamera}
                        className="flex-1 py-2.5 px-3 rounded-xl bg-cyan-600 hover:bg-cyan-700 disabled:bg-slate-300 text-white text-xs font-bold"
                      >
                        Enable Live Gaze Camera
                      </button>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={handleRecordAndAnalyzeLiveGaze}
                          className="flex-1 py-2.5 px-3 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold flex items-center justify-center gap-1.5"
                        >
                          {liveRecording ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                          <span>{liveRecording ? `Stop & Analyze (${liveElapsed}s)` : 'Record & Analyze Gaze (min 4s)'}</span>
                        </button>
                        <button
                          type="button"
                          onClick={stopLive}
                          className="py-2.5 px-3 rounded-xl border border-slate-300 bg-white text-xs font-semibold"
                        >
                          Close
                        </button>
                      </>
                    )}
                  </div>
                </div>
              )}

              {errorMsg && (
                <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">{errorMsg}</div>
              )}
              {statusStep && (
                <div className="p-3 rounded-xl bg-cyan-50 border border-cyan-200 text-cyan-900 text-xs flex items-center gap-2 font-semibold">
                  <RotateCw className="w-4 h-4 animate-spin shrink-0" />
                  <span>{statusStep}</span>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Saved Participant Media for Eye-Gaze Inspection */}
          {patientMediaList.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Inspect Saved Media Eye-Gaze Output</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {patientMediaList.slice(0, 6).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={async () => {
                      const d = await api.getMediaDetails(item.id);
                      setActiveMedia(d);
                      if (d.media_type === 'image') {
                        const blob = await api.fetchMediaBlob(d.id);
                        setPreviewImgUrl((prev) => {
                          if (prev) URL.revokeObjectURL(prev);
                          return URL.createObjectURL(blob);
                        });
                      }
                    }}
                    className={`w-full text-left p-2.5 rounded-xl border text-xs flex items-center justify-between ${
                      activeMedia?.id === item.id
                        ? 'bg-cyan-50 border-cyan-300 text-cyan-950 font-semibold'
                        : 'bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    <span className="truncate pr-2">[{item.media_type.toUpperCase()}] {item.original_filename}</span>
                    <span className="text-[11px] shrink-0">View</span>
                  </button>
                ))}
              </CardContent>
            </Card>
          )}
        </div>

        {/* Right: Detailed Eye-Gaze Observations */}
        <div className="lg:col-span-7 space-y-5">
          {!activeMedia?.analysis ? (
            <Card className="h-full min-h-[380px] flex items-center justify-center">
              <CardContent className="text-center max-w-md space-y-3 py-12">
                <Eye className="w-10 h-10 text-cyan-500 mx-auto" />
                <h3 className="text-base font-bold text-slate-900">Ready for Eye-Gaze Observation</h3>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Upload a video or photo, enable Live Gaze camera, or pick an existing recording on the left to inspect iris position, relative gaze direction, gaze changes over time, tracking coverage, and missing observations.
                </p>
              </CardContent>
            </Card>
          ) : (
            <>
              {/* Visual Overlay for Photo */}
              {activeMedia.media_type === 'image' && previewImgUrl && (
                <Card>
                  <CardHeader>
                    <CardTitle className="text-sm">Eye Contour & Iris Landmark Overlay (Face Landmarker)</CardTitle>
                  </CardHeader>
                  <CardContent className="flex justify-center bg-slate-950 rounded-b-2xl p-4">
                    <canvas ref={photoCanvasRef} className="max-h-[340px] max-w-full rounded-lg border border-slate-700" />
                  </CardContent>
                </Card>
              )}

              {/* Normalized Iris Box Visualization & Temporal Gaze Trajectory Chart */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Estimated Binocular Iris Position Overlay Diagram */}
                <Card>
                  <CardHeader>
                    <CardTitle className="text-sm">Estimated Binocular Iris Position</CardTitle>
                  </CardHeader>
                  <CardContent className="flex flex-col items-center space-y-2">
                    {(() => {
                      const hRatio =
                        activeMedia.media_type === 'video'
                          ? eyeSummary.mean_horizontal_ratio
                          : gaze.binocular_horizontal_ratio;
                      const vRatio =
                        activeMedia.media_type === 'video'
                          ? eyeSummary.mean_vertical_ratio
                          : gaze.binocular_vertical_ratio;
                      const hasGaze = hRatio !== null && hRatio !== undefined && vRatio !== null && vRatio !== undefined;
                      return hasGaze ? (
                        <svg viewBox="0 0 220 120" className="w-full max-w-[260px] bg-slate-950 rounded-xl border border-slate-800">
                          <ellipse cx="110" cy="60" rx="86" ry="42" fill="none" stroke="#10b981" strokeWidth="2" />
                          <line x1="24" y1="60" x2="196" y2="60" stroke="#334155" strokeDasharray="4 4" />
                          <line x1="110" y1="18" x2="110" y2="102" stroke="#334155" strokeDasharray="4 4" />
                          <circle
                            cx={30 + Number(hRatio) * 160}
                            cy={24 + Number(vRatio) * 72}
                            r="12"
                            fill="#f43f5e"
                            fillOpacity="0.85"
                            stroke="#ffffff"
                            strokeWidth="2"
                          />
                          <text x="10" y="114" fill="#94a3b8" fontSize="9">
                            H: {fmt(hRatio)} | V: {fmt(vRatio)} ({gaze.relative_gaze_direction || 'mean'})
                          </text>
                        </svg>
                      ) : (
                        <p className="text-xs text-slate-400 italic py-8">Iris coordinates unavailable / not detected.</p>
                      );
                    })()}
                  </CardContent>
                </Card>

                {/* Tracking Coverage & Detection Quality */}
                <Card>
                  <CardHeader>
                    <CardTitle className="text-sm">Tracking Coverage & Detection Quality</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-2 text-xs">
                    {activeMedia.media_type === 'video' ? (
                      <>
                        <div className="flex justify-between"><span>Face Coverage:</span><strong>{fmt(eyeSummary.face_detection_coverage_percent, '%')}</strong></div>
                        <div className="flex justify-between"><span>Eye Landmark Coverage:</span><strong>{fmt(eyeSummary.eye_detection_coverage_percent, '%')}</strong></div>
                        <div className="flex justify-between"><span>Iris Landmark Coverage:</span><strong>{fmt(eyeSummary.iris_detection_coverage_percent, '%')}</strong></div>
                        <div className="flex justify-between"><span>Missing Iris Frames:</span><strong>{fmt(missing.missing_iris_frames)} ({fmt(missing.missing_iris_percentage, '%')})</strong></div>
                        <div className="flex justify-between"><span>Mean Landmark Visibility:</span><strong>{fmt(missing.mean_landmark_visibility)}</strong></div>
                      </>
                    ) : (
                      <>
                        <div className="flex justify-between"><span>Face Detected:</span><strong>{fmt(gaze.face_detected)}</strong></div>
                        <div className="flex justify-between"><span>Iris Detected:</span><strong>{fmt(gaze.iris_detected)}</strong></div>
                        <div className="flex justify-between"><span>Relative Direction:</span><strong>{fmt(gaze.relative_gaze_direction)}</strong></div>
                        <div className="flex justify-between"><span>Sharpness (Laplacian):</span><strong>{fmt(iq.laplacian_variance_sharpness)}</strong></div>
                      </>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Gaze Changes & Patterns Over Time (Video) */}
              {activeMedia.media_type === 'video' && (
                <Card>
                  <CardHeader>
                    <CardTitle className="text-sm">Gaze Movement Patterns Over Time</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                      <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                        <span className="text-[10px] font-bold text-slate-500 uppercase">Transitions</span>
                        <p className="font-bold text-slate-900 mt-0.5">{fmt(gazeDyn.consecutive_valid_transitions)}</p>
                      </div>
                      <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                        <span className="text-[10px] font-bold text-slate-500 uppercase">Mean Velocity</span>
                        <p className="font-bold text-slate-900 mt-0.5">{fmt(gazeDyn.mean_gaze_velocity_per_sec, 'norm/s')}</p>
                      </div>
                      <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                        <span className="text-[10px] font-bold text-slate-500 uppercase">Fixation Windows</span>
                        <p className="font-bold text-slate-900 mt-0.5">{fmt(gazeDyn.fixation_like_periods_count)}</p>
                      </div>
                      <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                        <span className="text-[10px] font-bold text-slate-500 uppercase">Rapid Gaze Shifts</span>
                        <p className="font-bold text-slate-900 mt-0.5">{fmt(gazeDyn.rapid_gaze_shifts_count)}</p>
                      </div>
                    </div>

                    {validTimelinePts.length >= 2 ? (
                      <div className="space-y-1">
                        <p className="text-[11px] font-semibold text-slate-600">
                          Horizontal (cyan) & Vertical (amber) Normalized Gaze Ratio Trajectory Across Valid Frames
                        </p>
                        <svg viewBox="0 0 420 110" className="w-full h-28 bg-slate-950 rounded-xl border border-slate-800">
                          <polyline
                            fill="none"
                            stroke="#22d3ee"
                            strokeWidth="2"
                            points={validTimelinePts
                              .map((p, i) => {
                                const x = 10 + (i / Math.max(1, validTimelinePts.length - 1)) * 400;
                                const y = 95 - Number(p.binocular_horizontal_ratio) * 80;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ')}
                          />
                          <polyline
                            fill="none"
                            stroke="#fbbf24"
                            strokeWidth="2"
                            points={validTimelinePts
                              .map((p, i) => {
                                const x = 10 + (i / Math.max(1, validTimelinePts.length - 1)) * 400;
                                const y = 95 - Number(p.binocular_vertical_ratio) * 80;
                                return `${x.toFixed(1)},${y.toFixed(1)}`;
                              })
                              .join(' ')}
                          />
                        </svg>
                      </div>
                    ) : (
                      <p className="text-xs text-slate-400 italic">Insufficient consecutive valid iris detections to plot gaze curve.</p>
                    )}

                    <div className="text-xs text-slate-600 flex justify-between border-t border-slate-100 pt-2">
                      <span>Head Angular Speed:</span>
                      <strong>{fmt((headMotion.mean_head_angular_speed_deg_per_sec || {}).value, 'deg/s')}</strong>
                    </div>
                  </CardContent>
                </Card>
              )}

              {/* Unavailable Observations & Caveats */}
              <Card>
                <CardHeader>
                  <CardTitle className="text-sm flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-600" />
                    <span>Unavailable Observations & Sensor Caveats</span>
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-xs text-slate-700">
                  <ul className="list-disc pl-4 space-y-1">
                    {unavailableNotes.map((n, idx) => (
                      <li key={idx}>{n}</li>
                    ))}
                  </ul>
                  <Badge variant="outline">Non-Diagnostic Eye/Iris Geometry Only</Badge>
                </CardContent>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
