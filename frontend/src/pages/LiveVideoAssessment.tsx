import React, { useEffect, useRef, useState } from 'react';
import {
  Video,
  Camera,
  Play,
  Square,
  RotateCcw,
  Upload,
  RotateCw,
  AlertCircle,
  ShieldAlert,
  Activity,
} from 'lucide-react';
import { api } from '../services/api';
import { LiveFrameProbeResponse, MediaUploadItem, Patient } from '../types';
import { ParticipantConsentBar } from '../components/vision/ParticipantConsentBar';
import { ObservationReportView, MANDATORY_DISCLAIMER } from '../components/vision/ObservationReportView';
import { drawLandmarkOverlaysOnCanvas } from '../components/vision/landmarkCanvas';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';
import { Badge } from '../components/ui/Badge';

interface LiveVideoAssessmentProps {
  onNavigateToAssessment?: () => void;
}

export const LiveVideoAssessment: React.FC<LiveVideoAssessmentProps> = () => {
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [taskContext, setTaskContext] = useState<string>('structured_joint_attention');
  const [trainingAuthorized, setTrainingAuthorized] = useState<boolean>(false);
  const [liveTrackingEnabled, setLiveTrackingEnabled] = useState<boolean>(true);
  const [liveProbe, setLiveProbe] = useState<LiveFrameProbeResponse | null>(null);

  const [cameraState, setCameraState] = useState<
    'idle' | 'starting' | 'ready' | 'recording' | 'reviewing' | 'processing' | 'error'
  >('idle');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedMimeType, setRecordedMimeType] = useState<string>('video/webm');
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [statusStep, setStatusStep] = useState<string | null>(null);
  const [analyzedMedia, setAnalyzedMedia] = useState<MediaUploadItem | null>(null);

  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const probeInFlightRef = useRef<boolean>(false);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerRef = useRef<number | null>(null);

  const stopCameraStream = () => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore stop failure
      }
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = null;
    }
  };

  useEffect(() => {
    return () => {
      stopCameraStream();
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Real-time OpenCV + MediaPipe live visual tracking loop during active camera preview/recording
  useEffect(() => {
    const active = (cameraState === 'ready' || cameraState === 'recording') && liveTrackingEnabled;
    if (!active || !selectedPatient || selectedPatient.consent_status !== 'granted') {
      if (overlayCanvasRef.current) {
        const ctx = overlayCanvasRef.current.getContext('2d');
        if (ctx) ctx.clearRect(0, 0, overlayCanvasRef.current.width, overlayCanvasRef.current.height);
      }
      return;
    }

    const interval = window.setInterval(async () => {
      const video = liveVideoRef.current;
      const overlay = overlayCanvasRef.current;
      if (!video || !overlay || video.readyState < 2 || probeInFlightRef.current) return;
      if (video.videoWidth < 128 || video.videoHeight < 128) return;

      probeInFlightRef.current = true;
      try {
        const snap = document.createElement('canvas');
        snap.width = video.videoWidth;
        snap.height = video.videoHeight;
        const sCtx = snap.getContext('2d');
        if (!sCtx) return;
        sCtx.drawImage(video, 0, 0, snap.width, snap.height);

        const blob: Blob | null = await new Promise((resolve) =>
          snap.toBlob((b) => resolve(b), 'image/jpeg', 0.78)
        );
        if (!blob) return;

        const fd = new FormData();
        fd.append('patient_id', selectedPatient.id);
        fd.append('task_context', taskContext);
        fd.append('file', blob, 'live_frame.jpg');

        const res = await api.probeLiveFrame(fd);
        setLiveProbe(res);

        overlay.width = snap.width;
        overlay.height = snap.height;
        const oCtx = overlay.getContext('2d');
        if (oCtx) {
          oCtx.clearRect(0, 0, overlay.width, overlay.height);
          drawLandmarkOverlaysOnCanvas(oCtx, overlay.width, overlay.height, res.landmark_overlays, {
            showPose: true,
            showHands: true,
            showEyesAndIris: true,
            showObjects: true,
          });
        }
      } catch {
        // Keep preview smooth if an individual transient probe skips
      } finally {
        probeInFlightRef.current = false;
      }
    }, 1100);

    return () => window.clearInterval(interval);
  }, [cameraState, liveTrackingEnabled, selectedPatient, taskContext]);

  const isConsentGranted = selectedPatient?.consent_status === 'granted';

  const handleStartCamera = async () => {
    if (!isConsentGranted) {
      setErrorMsg('Guardian consent must be granted before activating the camera.');
      setCameraState('error');
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setErrorMsg('This browser or context does not support camera access (getUserMedia unavailable). Please use HTTPS/localhost in Chrome, Edge, or Safari.');
      setCameraState('error');
      return;
    }

    setErrorMsg(null);
    setLiveProbe(null);
    setCameraState('starting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
        audio: false,
      });
      streamRef.current = stream;
      if (liveVideoRef.current) {
        liveVideoRef.current.srcObject = stream;
        await liveVideoRef.current.play();
      }
      setCameraState('ready');
    } catch (err: any) {
      let friendly = 'Unable to open camera.';
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        friendly = 'Camera permission denied. Allow camera access in your browser site settings and retry.';
      } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
        friendly = 'No camera device was found on this system. Connect a webcam or use Upload Video Analysis instead.';
      } else if (err?.name === 'NotReadableError') {
        friendly = 'Camera hardware is currently in use by another application.';
      } else if (err?.message) {
        friendly = `Camera error: ${err.message}`;
      }
      setErrorMsg(friendly);
      setCameraState('error');
    }
  };

  const handleStartRecording = () => {
    if (!streamRef.current) {
      setErrorMsg('Camera stream is not active.');
      return;
    }
    if (typeof MediaRecorder === 'undefined') {
      setErrorMsg('MediaRecorder API is unavailable in this browser.');
      setCameraState('error');
      return;
    }

    setErrorMsg(null);
    setAnalyzedMedia(null);
    chunksRef.current = [];
    setElapsedSeconds(0);

    const candidateMimes = [
      'video/webm;codecs=vp8',
      'video/webm',
      'video/mp4',
    ];
    const supportedMime = candidateMimes.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    try {
      const recorder = supportedMime
        ? new MediaRecorder(streamRef.current, { mimeType: supportedMime })
        : new MediaRecorder(streamRef.current);

      const finalMime = (recorder.mimeType || supportedMime || 'video/webm').split(';')[0];
      setRecordedMimeType(finalMime);

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onerror = () => {
        setErrorMsg('Live video recording encountered a browser capture error.');
        setCameraState('error');
      };

      recorder.onstop = () => {
        if (timerRef.current) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        const blob = new Blob(chunksRef.current, { type: finalMime });
        if (blob.size === 0) {
          setErrorMsg('Recording produced an empty video file. Please try recording for at least 4 seconds.');
          setCameraState('ready');
          return;
        }
        if (recordedUrl) URL.revokeObjectURL(recordedUrl);
        const url = URL.createObjectURL(blob);
        setRecordedBlob(blob);
        setRecordedUrl(url);
        setCameraState('reviewing');
      };

      recorderRef.current = recorder;
      recorder.start(250);
      setCameraState('recording');

      const startedAt = Date.now();
      timerRef.current = window.setInterval(() => {
        const secs = Math.floor((Date.now() - startedAt) / 1000);
        setElapsedSeconds(secs);
      }, 250);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to start MediaRecorder.');
      setCameraState('error');
    }
  };

  const handleStopRecording = () => {
    if (recorderRef.current && recorderRef.current.state === 'recording') {
      recorderRef.current.stop();
    }
  };

  const handleReRecord = () => {
    if (recordedUrl) {
      URL.revokeObjectURL(recordedUrl);
    }
    setRecordedBlob(null);
    setRecordedUrl(null);
    setElapsedSeconds(0);
    setErrorMsg(null);
    setCameraState(streamRef.current ? 'ready' : 'idle');
  };

  const handleSubmitRecording = async () => {
    if (!selectedPatient || !isConsentGranted) {
      setErrorMsg('Verified guardian consent is required before uploading a recording.');
      return;
    }
    if (!recordedBlob) {
      setErrorMsg('No recorded clip available to submit.');
      return;
    }

    setCameraState('processing');
    setErrorMsg(null);
    try {
      const ext = recordedMimeType.includes('mp4') ? 'mp4' : 'webm';
      const file = new File(
        [recordedBlob],
        `live_camera_${Date.now()}.${ext}`,
        { type: recordedMimeType }
      );

      setStatusStep('1/3 Uploading live camera clip & running OpenCV validation...');
      const fd = new FormData();
      fd.append('patient_id', selectedPatient.id);
      fd.append('file', file);
      fd.append('media_type', 'video');
      fd.append('task_context', taskContext);
      fd.append('media_training_authorized', String(trainingAuthorized));
      const uploaded = await api.uploadMedia(fd);

      setStatusStep('2/3 Running Pose, Hand, Face-Iris & YOLO11n temporal analysis...');
      await api.analyzeMedia(uploaded.id, {
        task_context: taskContext,
        extract_repetitive_patterns: true,
        measure_gaze_orientation: true,
        observe_joint_attention: true,
      });

      setStatusStep('3/3 Finalizing verified observation report...');
      const detail = await api.getMediaDetails(uploaded.id);
      setAnalyzedMedia(detail);
      setCameraState('reviewing');
    } catch (err: any) {
      setErrorMsg(
        err?.message ||
          'OpenCV backend could not process the recorded clip (minimum 3 seconds required). Try recording 5–15 seconds.'
      );
      setCameraState('reviewing');
    } finally {
      setStatusStep(null);
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-bold mb-2">
            <Video className="w-3.5 h-3.5" />
            <span>3. LIVE CAMERA ANALYSIS (LIVE TRACKING + RECORDING → OPENCV PIPELINE)</span>
          </div>
          <h1 className="text-2xl font-extrabold text-slate-900">
            Live Camera Tracking & Observation Studio
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Consent-gated webcam observation with live OpenCV / MediaPipe Pose, Hand, and Eye-Iris tracking overlays, recording, review playback, and full temporal extraction.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant="outline">
            State: {cameraState.toUpperCase()}
          </Badge>
          <button
            type="button"
            onClick={() => setLiveTrackingEnabled((v) => !v)}
            className={`text-xs font-bold px-3 py-1.5 rounded-xl border transition-colors ${
              liveTrackingEnabled
                ? 'bg-emerald-600 text-white border-emerald-600'
                : 'bg-white text-slate-700 border-slate-300'
            }`}
          >
            Live Tracking HUD: {liveTrackingEnabled ? 'ON' : 'OFF'}
          </button>
        </div>
      </div>

      <div className="p-3.5 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Research-based developmental screening support — not a diagnosis.</strong> {MANDATORY_DISCLAIMER}
        </div>
      </div>

      {selectedPatient?.is_synthetic && (
        <div className="p-3.5 rounded-xl bg-purple-50 border border-purple-300 flex items-start gap-3 text-xs text-purple-950">
          <Activity className="w-5 h-5 text-purple-700 shrink-0 mt-0.5" />
          <div>
            <strong>DEVELOPER WEBCAM TEST SESSION (SYNTHETIC PROFILE):</strong>{' '}
            You may test your own webcam permissions, live frame landmarks, and recording preview safely. Recordings stay in browser memory and are <strong>NOT saved</strong> on the server unless you explicitly click Save &amp; Run Analysis.
          </div>
        </div>
      )}

      <ParticipantConsentBar
        selectedPatientId={selectedPatient?.id || ''}
        onSelectPatient={(p) => {
          setSelectedPatient(p);
          setAnalyzedMedia(null);
        }}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base flex items-center justify-between">
                <span className="flex items-center gap-2">
                  <Camera className="w-4 h-4 text-emerald-600" />
                  <span>Live Camera & Visual Tracking</span>
                </span>
                {cameraState === 'recording' && (
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold text-rose-600 animate-pulse">
                    <span className="w-2.5 h-2.5 rounded-full bg-rose-600" />
                    REC {elapsedSeconds}s
                  </span>
                )}
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <label className="text-xs font-semibold text-slate-700 block mb-1.5">
                  Observation Context
                </label>
                <select
                  value={taskContext}
                  onChange={(e) => setTaskContext(e.target.value)}
                  className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-slate-800"
                >
                  <option value="structured_joint_attention">Structured Joint Attention</option>
                  <option value="toy_play">Interactive Toy & Object Engagement</option>
                  <option value="free_movement">Motor & Postural Movement</option>
                </select>
              </div>

              <div className="relative aspect-video rounded-xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center">
                {cameraState === 'reviewing' || (cameraState === 'processing' && recordedUrl) ? (
                  <video
                    src={recordedUrl || undefined}
                    controls
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <>
                    <video
                      ref={liveVideoRef}
                      muted
                      playsInline
                      className={`w-full h-full object-cover ${
                        cameraState === 'ready' || cameraState === 'recording' ? 'block' : 'hidden'
                      }`}
                    />
                    <canvas
                      ref={overlayCanvasRef}
                      className={`absolute inset-0 w-full h-full object-cover pointer-events-none ${
                        (cameraState === 'ready' || cameraState === 'recording') && liveTrackingEnabled
                          ? 'block'
                          : 'hidden'
                      }`}
                    />
                  </>
                )}

                {(cameraState === 'idle' || cameraState === 'starting' || cameraState === 'error') && (
                  <div className="text-center p-6 text-slate-300 space-y-2">
                    <Video className="w-10 h-10 mx-auto text-slate-500" />
                    <p className="text-xs font-medium">
                      {cameraState === 'starting'
                        ? 'Requesting browser camera permission...'
                        : 'Click "Enable Camera" below to start live visual tracking preview.'}
                    </p>
                  </div>
                )}
              </div>

              {/* Live Visual Tracking Telemetry Bar */}
              {(cameraState === 'ready' || cameraState === 'recording') && liveTrackingEnabled && (
                <div className="p-3 rounded-xl bg-slate-900 text-slate-100 text-[11px] space-y-1.5">
                  <div className="flex items-center justify-between font-bold text-emerald-300">
                    <span className="flex items-center gap-1.5">
                      <Activity className="w-3.5 h-3.5" /> Live MediaPipe + OpenCV HUD
                    </span>
                    <span>
                      {liveProbe
                        ? `Sharpness: ${liveProbe.quality_metrics.laplacian_variance_sharpness ?? '—'} | ${liveProbe.quality_metrics.lighting_status ?? '—'}`
                        : 'Waiting for first frame probe...'}
                    </span>
                  </div>
                  {liveProbe && (
                    <div className="grid grid-cols-3 gap-2 pt-1 text-[10px] text-slate-300">
                      <div>Pose: {liveProbe.movement_and_pose.pose_detected ? `${liveProbe.movement_and_pose.landmarks_detected_count}/33 pts` : 'Not detected'}</div>
                      <div>Hands: {liveProbe.gesture_and_actions.hand_count ?? 0} localized</div>
                      <div>Gaze: {liveProbe.gaze_measurements.relative_gaze_direction || 'No iris'}</div>
                    </div>
                  )}
                </div>
              )}

              <label className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer text-xs">
                <input
                  type="checkbox"
                  checked={trainingAuthorized}
                  onChange={(e) => setTrainingAuthorized(e.target.checked)}
                  className="mt-0.5 rounded text-emerald-600"
                />
                <span className="text-slate-600 leading-tight">
                  <strong className="text-slate-800 block">Optional ML Training Authorization</strong>
                  Default off. Check only with explicit guardian approval.
                </span>
              </label>

              {errorMsg && (
                <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{errorMsg}</span>
                </div>
              )}

              {statusStep && (
                <div className="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 text-xs flex items-center gap-2 font-semibold">
                  <RotateCw className="w-4 h-4 animate-spin shrink-0" />
                  <span>{statusStep}</span>
                </div>
              )}

              <div className="flex flex-wrap gap-2.5">
                {(cameraState === 'idle' || cameraState === 'error') && (
                  <button
                    type="button"
                    disabled={!isConsentGranted}
                    onClick={handleStartCamera}
                    className="flex-1 py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 disabled:bg-slate-300 text-white text-xs font-bold flex items-center justify-center gap-2"
                  >
                    <Camera className="w-4 h-4" />
                    <span>Enable Camera</span>
                  </button>
                )}

                {cameraState === 'ready' && (
                  <>
                    <button
                      type="button"
                      onClick={handleStartRecording}
                      className="flex-1 py-2.5 px-4 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold flex items-center justify-center gap-2"
                    >
                      <Play className="w-4 h-4" />
                      <span>Start Recording (min 4s)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        stopCameraStream();
                        setCameraState('idle');
                      }}
                      className="py-2.5 px-3 rounded-xl border border-slate-300 bg-white text-slate-700 text-xs font-semibold"
                    >
                      Close Camera
                    </button>
                  </>
                )}

                {cameraState === 'recording' && (
                  <button
                    type="button"
                    onClick={handleStopRecording}
                    className="w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold flex items-center justify-center gap-2"
                  >
                    <Square className="w-4 h-4" />
                    <span>
                      Stop Recording ({elapsedSeconds}s{elapsedSeconds < 4 ? ' — aim for >= 4s' : ''})
                    </span>
                  </button>
                )}

                {cameraState === 'reviewing' && (
                  <>
                    <button
                      type="button"
                      onClick={handleSubmitRecording}
                      className="flex-1 py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-bold flex items-center justify-center gap-2"
                    >
                      <Upload className="w-4 h-4" />
                      <span>Analyze Recording with OpenCV</span>
                    </button>
                    <button
                      type="button"
                      onClick={handleReRecord}
                      className="py-2.5 px-3.5 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-semibold flex items-center gap-1.5"
                    >
                      <RotateCcw className="w-4 h-4" />
                      <span>Re-record</span>
                    </button>
                  </>
                )}
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="lg:col-span-7">
          {analyzedMedia ? (
            <ObservationReportView media={analyzedMedia} patient={selectedPatient} />
          ) : (
            <Card className="h-full min-h-[380px] flex items-center justify-center">
              <CardContent className="text-center max-w-md space-y-3 py-12">
                <Video className="w-10 h-10 text-emerald-500 mx-auto" />
                <h3 className="text-base font-bold text-slate-900">
                  Live Camera Output & Unified Observations
                </h3>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Enable your camera to see real-time MediaPipe Pose, Hand, and Eye-Iris tracking overlays, record at least 4 seconds, review playback, and generate a full observation & PDF report.
                </p>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
