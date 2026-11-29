import React, { useEffect, useState } from 'react';
import { Camera, Upload, RotateCw, AlertCircle, ShieldAlert } from 'lucide-react';
import { api } from '../services/api';
import { MediaUploadItem, Patient } from '../types';
import { ParticipantConsentBar } from '../components/vision/ParticipantConsentBar';
import { ObservationReportView, MANDATORY_DISCLAIMER } from '../components/vision/ObservationReportView';
import { Card, CardContent, CardHeader, CardTitle } from '../components/ui/Card';

interface PhotoAnalysisPageProps {
  onNavigateToVideo?: () => void;
}

const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const ALLOWED_EXTS = ['.jpg', '.jpeg', '.png', '.webp'];

export const PhotoAnalysisPage: React.FC<PhotoAnalysisPageProps> = ({
  onNavigateToVideo,
}) => {
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [taskContext, setTaskContext] = useState<string>('structured_tabletop_assessment');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [securePreviewUrl, setSecurePreviewUrl] = useState<string | null>(null);
  const [trainingAuthorized, setTrainingAuthorized] = useState<boolean>(false);

  const [statusStep, setStatusStep] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [analyzedMedia, setAnalyzedMedia] = useState<MediaUploadItem | null>(null);
  const [recentPhotos, setRecentPhotos] = useState<MediaUploadItem[]>([]);

  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
      if (securePreviewUrl) URL.revokeObjectURL(securePreviewUrl);
    };
  }, [localPreviewUrl, securePreviewUrl]);

  useEffect(() => {
    if (!selectedPatient) {
      setRecentPhotos([]);
      return;
    }
    api.getPatientMedia(selectedPatient.id)
      .then((list) => setRecentPhotos(list.filter((m) => m.media_type === 'image')))
      .catch(() => setRecentPhotos([]));
  }, [selectedPatient]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setErrorMsg(null);
    const file = e.target.files?.[0];
    if (!file) return;

    const lower = file.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) {
      setErrorMsg('Unsupported image format. Please upload JPEG, JPG, PNG, or WEBP.');
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      setErrorMsg('Image exceeds maximum size of 15 MB.');
      setSelectedFile(null);
      return;
    }

    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setSelectedFile(file);
    setLocalPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyzePhoto = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || selectedPatient.consent_status !== 'granted') {
      setErrorMsg('Verified guardian consent is required before analyzing a photograph.');
      return;
    }
    if (!selectedFile) {
      setErrorMsg('Please select a JPEG, PNG, or WEBP photo first.');
      return;
    }

    setIsProcessing(true);
    setErrorMsg(null);
    try {
      setStatusStep('1/3 Uploading privately & decoding with OpenCV...');
      const fd = new FormData();
      fd.append('patient_id', selectedPatient.id);
      fd.append('file', selectedFile);
      fd.append('media_type', 'image');
      fd.append('task_context', taskContext);
      fd.append('media_training_authorized', String(trainingAuthorized));
      const uploaded = await api.uploadMedia(fd);

      setStatusStep('2/3 Running OpenCV quality checks & MediaPipe static landmarks...');
      await api.analyzeMedia(uploaded.id, { task_context: taskContext });

      setStatusStep('3/3 Loading verified observation summary...');
      const detail = await api.getMediaDetails(uploaded.id);
      setAnalyzedMedia(detail);

      // Load authenticated blob URL for non-public canvas preview
      try {
        const blob = await api.fetchMediaBlob(uploaded.id);
        if (securePreviewUrl) URL.revokeObjectURL(securePreviewUrl);
        setSecurePreviewUrl(URL.createObjectURL(blob));
      } catch {
        // Fallback to local object URL if needed
      }

      const list = await api.getPatientMedia(selectedPatient.id);
      setRecentPhotos(list.filter((m) => m.media_type === 'image'));
    } catch (err: any) {
      setErrorMsg(err?.message || 'Photo validation or OpenCV analysis failed.');
    } finally {
      setIsProcessing(false);
      setStatusStep(null);
    }
  };

  const handleSelectSavedPhoto = async (item: MediaUploadItem) => {
    setErrorMsg(null);
    try {
      const detail = await api.getMediaDetails(item.id);
      setAnalyzedMedia(detail);
      const blob = await api.fetchMediaBlob(item.id);
      if (securePreviewUrl) URL.revokeObjectURL(securePreviewUrl);
      setSecurePreviewUrl(URL.createObjectURL(blob));
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to load photo observation.');
    }
  };

  const isConsentGranted = selectedPatient?.consent_status === 'granted';

  return (
    <div className="max-w-6xl mx-auto space-y-6 pb-12">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-50 border border-teal-200 text-teal-800 text-xs font-bold mb-2">
            <Camera className="w-3.5 h-3.5" />
            <span>A. PHOTO ANALYSIS (OPENCV + STATIC LANDMARKS)</span>
          </div>
          <h1 className="text-2xl font-extrabold text-slate-900">
            OpenCV Photo Quality & Static Landmark Inspector
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect sharpness, lighting, pose/hand/eye-iris landmarks, and scene objects. Strictly non-diagnostic — never classifies autism from facial features or photos.
          </p>
        </div>

        {onNavigateToVideo && (
          <button
            type="button"
            onClick={onNavigateToVideo}
            className="text-xs font-semibold px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 shrink-0"
          >
            Need Movement Over Time? Switch to Video Analysis
          </button>
        )}
      </div>

      {/* Safeguard Banner */}
      <div className="p-3.5 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <strong>Static Photo Constraint:</strong> Temporal metrics (movement velocity, hand frequency, gaze transitions) cannot be computed from a photograph. {MANDATORY_DISCLAIMER}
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
        {/* Upload Panel */}
        <div className="lg:col-span-5 space-y-4">
          <Card>
            <CardHeader>
              <CardTitle className="text-base flex items-center gap-2">
                <Upload className="w-4 h-4 text-teal-600" />
                <span>Upload Photograph (.jpg, .jpeg, .png, .webp)</span>
              </CardTitle>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleAnalyzePhoto} className="space-y-4">
                <div>
                  <label className="text-xs font-semibold text-slate-700 block mb-1.5">
                    Activity Setting Context
                  </label>
                  <select
                    value={taskContext}
                    onChange={(e) => setTaskContext(e.target.value)}
                    className="w-full text-xs bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-slate-800"
                  >
                    <option value="structured_tabletop_assessment">Structured Tabletop Activity</option>
                    <option value="structured_joint_attention">Structured Joint Attention Frame</option>
                    <option value="toy_play">Free Play Mat / Toy Engagement</option>
                    <option value="classroom_station">Classroom Activity Station</option>
                  </select>
                </div>

                <div>
                  <label className="text-xs font-semibold text-slate-700 block mb-1.5">
                    Select Photo File (max 15 MB, min 128x128)
                  </label>
                  <input
                    type="file"
                    accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
                    onChange={handleFileChange}
                    className="w-full text-xs text-slate-600 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-teal-50 file:text-teal-700 hover:file:bg-teal-100 cursor-pointer border border-slate-200 rounded-lg p-1 bg-slate-50"
                  />
                  <div className="mt-2 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={async () => {
                        setErrorMsg(null);
                        try {
                          const f = await api.fetchSampleDevMediaFile('photo', 'dev_sample_portrait.png', 'image/png');
                          if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
                          setSelectedFile(f);
                          setLocalPreviewUrl(URL.createObjectURL(f));
                        } catch (err: any) {
                          setErrorMsg(err?.message || 'Unable to load sample test image.');
                        }
                      }}
                      className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-purple-50 hover:bg-purple-100 text-purple-800 border border-purple-200"
                    >
                      Load Sample Dev Test Image
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        setErrorMsg(null);
                        try {
                          const f = await api.fetchSampleDevMediaFile('photo_no_landmarks', 'dev_sample_no_landmarks.png', 'image/png');
                          if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
                          setSelectedFile(f);
                          setLocalPreviewUrl(URL.createObjectURL(f));
                        } catch (err: any) {
                          setErrorMsg(err?.message || 'Unable to load no-landmark test card.');
                        }
                      }}
                      className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-300"
                    >
                      Load No-Landmark Test Card
                    </button>
                  </div>
                </div>

                {localPreviewUrl && (
                  <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-950 p-2 flex justify-center">
                    <img
                      src={localPreviewUrl}
                      alt="Selected preview"
                      className="max-h-48 object-contain rounded"
                    />
                  </div>
                )}

                <label className="flex items-start gap-2.5 p-3 rounded-xl bg-slate-50 border border-slate-200 cursor-pointer text-xs">
                  <input
                    type="checkbox"
                    checked={trainingAuthorized}
                    onChange={(e) => setTrainingAuthorized(e.target.checked)}
                    className="mt-0.5 rounded text-teal-600"
                  />
                  <span className="text-slate-600 leading-tight">
                    <strong className="text-slate-800 block">Optional ML Training Authorization</strong>
                    Keep unchecked unless guardian separately consented to model research use.
                  </span>
                </label>

                {errorMsg && (
                  <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{errorMsg}</span>
                  </div>
                )}

                {statusStep && (
                  <div className="p-3 rounded-xl bg-teal-50 border border-teal-200 text-teal-800 text-xs flex items-center gap-2 font-semibold">
                    <RotateCw className="w-4 h-4 animate-spin shrink-0" />
                    <span>{statusStep}</span>
                  </div>
                )}

                <button
                  type="submit"
                  disabled={!selectedFile || !isConsentGranted || isProcessing}
                  className="w-full py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white text-xs font-bold shadow-xs transition-colors"
                >
                  {isProcessing ? 'Running OpenCV Photo Pipeline...' : 'Validate & Analyze Photo'}
                </button>
              </form>
            </CardContent>
          </Card>

          {recentPhotos.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle className="text-sm">Saved Photos for Participant</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {recentPhotos.slice(0, 6).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectSavedPhoto(item)}
                    className={`w-full text-left p-2.5 rounded-xl border text-xs transition-colors flex items-center justify-between ${
                      analyzedMedia?.id === item.id
                        ? 'bg-teal-50 border-teal-300 text-teal-900'
                        : 'bg-slate-50 border-slate-200 hover:bg-slate-100 text-slate-700'
                    }`}
                  >
                    <span className="font-semibold truncate pr-2">{item.original_filename}</span>
                    <span className="text-[11px] text-slate-500 shrink-0">
                      {item.analysis ? 'View Report' : 'Pending'}
                    </span>
                  </button>
                ))}
              </CardContent>
            </Card>
          )}
        </div>

        {/* Results Panel */}
        <div className="lg:col-span-7">
          {analyzedMedia ? (
            <ObservationReportView
              media={analyzedMedia}
              patient={selectedPatient}
              previewImageUrl={securePreviewUrl || localPreviewUrl}
            />
          ) : (
            <Card className="h-full min-h-[380px] flex items-center justify-center">
              <CardContent className="text-center max-w-md space-y-3 py-12">
                <Camera className="w-10 h-10 text-teal-500 mx-auto" />
                <h3 className="text-base font-bold text-slate-900">
                  Ready for OpenCV Photo Analysis
                </h3>
                <p className="text-xs text-slate-500 leading-relaxed">
                  Upload a JPEG, PNG, or WEBP photograph above. OpenCV computes blur sharpness, lighting exposure, and extracts supported static pose, hand, eye/iris, and object overlays without classifying autism.
                </p>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
