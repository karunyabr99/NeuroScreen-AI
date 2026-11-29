import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  CheckCircle2,
  Download,
  Eye,
  Hand,
  ShieldCheck,
  Clock,
} from 'lucide-react';
import { api } from '../../services/api';
import { LandmarkOverlaysPayload, MediaUploadItem, Patient } from '../../types';
import { downloadBlobAsFile, formatDateTime } from '../../lib/utils';
import { Card, CardContent, CardHeader, CardTitle } from '../ui/Card';
import { Badge } from '../ui/Badge';
import { drawLandmarkOverlaysOnCanvas } from './landmarkCanvas';

interface ObservationReportViewProps {
  media: MediaUploadItem;
  patient?: Patient | null;
  previewImageUrl?: string | null;
}

export const MANDATORY_DISCLAIMER =
  'NeuroScreen AI provides experimental computer-vision observations and developmental screening support. It does not diagnose autism. Its visual measurements are not independently clinically validated and must not replace professional assessment.';

function formatMetric(val: any, unit = ''): string {
  if (val === null || val === undefined || val === '') {
    return 'Unavailable / not detected';
  }
  if (typeof val === 'boolean') {
    return val ? 'Yes' : 'No';
  }
  if (typeof val === 'number') {
    const rounded = Number.isInteger(val) ? String(val) : Number(val.toFixed(4)).toString();
    return unit ? `${rounded} ${unit}` : rounded;
  }
  return unit ? `${String(val)} ${unit}` : String(val);
}

const MetricRow: React.FC<{ label: string; value: any; unit?: string }> = ({ label, value, unit }) => {
  const unavailable = value === null || value === undefined || value === '';
  return (
    <div className="flex items-center justify-between gap-3 py-1.5 border-b border-slate-100 last:border-b-0 text-xs">
      <span className="text-slate-600">{label}</span>
      <span className={`font-semibold text-right ${unavailable ? 'text-slate-400 italic' : 'text-slate-900'}`}>
        {formatMetric(value, unit)}
      </span>
    </div>
  );
};

export const ObservationReportView: React.FC<ObservationReportViewProps> = ({
  media,
  patient,
  previewImageUrl,
}) => {
  const analysis = media.analysis;
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const iq = analysis?.image_quality_and_context || {};
  const mpose = analysis?.movement_and_pose || {};
  const gesture = analysis?.gesture_and_actions || {};
  const gaze = analysis?.gaze_measurements || {};
  const joint = analysis?.joint_attention_observations || {};
  const overlays: LandmarkOverlaysPayload | undefined = iq.landmark_overlays;
  const tf = iq.temporal_features || {};
  const ucv = iq.unified_cv_observations || {};
  const featureValidity = iq.feature_validity || tf.feature_validity || {};
  const missingDataSummary = iq.missing_data_summary || tf.missing_data_summary || {};
  const isVideo = media.media_type === 'video';

  // Render photo landmark overlay on canvas when available
  useEffect(() => {
    if (!previewImageUrl || !overlays || !canvasRef.current || media.media_type !== 'image') return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);

      if (!showOverlay) return;
      drawLandmarkOverlaysOnCanvas(ctx, canvas.width, canvas.height, overlays, {
        showPose: true,
        showHands: true,
        showEyesAndIris: true,
        showObjects: true,
      });
    };
    img.src = previewImageUrl;
  }, [previewImageUrl, overlays, showOverlay, media.media_type]);

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setPdfError(null);
    try {
      const blob = await api.downloadMediaReportPdf(media.id);
      downloadBlobAsFile(blob, `neuroscreen_${media.media_type}_${media.id.slice(0, 8)}.pdf`);
    } catch (err: any) {
      setPdfError(err?.message || 'Unable to generate PDF observation report.');
    } finally {
      setDownloadingPdf(false);
    }
  };

  if (!analysis) {
    return (
      <Card>
        <CardContent className="py-8 text-center text-sm text-slate-600">
          Analysis has not completed for this media record yet.
        </CardContent>
      </Card>
    );
  }

  const poseSummary = ucv.pose_summary || mpose.pose_summary || {};
  const handSummary = ucv.hand_summary || gesture.hand_summary || {};
  const personSummary = ucv.person_detections_summary || joint.person_detections_summary || iq.person_detections || {};
  const objectSummary = ucv.object_detections_summary || joint.object_detections_summary || iq.object_detections || {};
  const eyeSummary = gaze.eye_gaze_summary || {};
  const gazeDynamics = gaze.temporal_gaze_dynamics || {};
  const headMotion = tf.head_motion_features || gaze.head_motion_features || {};
  const objTemporal = joint.object_tracking_features || tf.object_tracking_features || {};

  const completenessPct: number | null =
    typeof featureValidity.overall_feature_completeness_percent === 'number'
      ? featureValidity.overall_feature_completeness_percent
      : null;

  return (
    <div className="space-y-6">
      {/* Synthetic Test Mode Watermark Banner */}
      {patient?.is_synthetic && (
        <div className="bg-purple-50 border border-purple-300 text-purple-950 rounded-2xl px-4 py-3 text-xs flex items-center gap-2.5">
          <AlertTriangle className="w-4 h-4 text-purple-700 shrink-0" />
          <div>
            <strong>SYNTHETIC TEST DATA — NOT A REAL CLINICAL ASSESSMENT:</strong>{' '}
            Generated using development-only synthetic testing mode. Strictly isolated from real research cohorts.
          </div>
        </div>
      )}

      {/* Header & PDF Action */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={isVideo ? 'default' : 'success'}>
              {isVideo ? 'OpenCV Video Observation' : 'OpenCV Photo Observation'}
            </Badge>
            <Badge variant="outline">{media.media_quality_status.replace(/_/g, ' ')}</Badge>
            {patient && patient.age_months < 12 && (
              <Badge variant="warning">Under 12 Months — Observation Only</Badge>
            )}
          </div>
          <h3 className="text-lg font-extrabold text-slate-900">
            Unified Visual Observation Report — {media.original_filename}
          </h3>
          <p className="text-xs text-slate-500">
            Participant: <span className="font-semibold text-slate-700">{patient?.anonymized_id || media.patient_id.slice(0, 8)}</span>
            {patient ? ` (${patient.age_months} months)` : ''} • Recorded: {formatDateTime(media.created_at)}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleDownloadPdf}
            disabled={downloadingPdf}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:bg-slate-400 text-white text-xs font-bold shadow-xs transition-colors"
          >
            <Download className="w-4 h-4" />
            <span>{downloadingPdf ? 'Generating PDF...' : 'Download PDF Report'}</span>
          </button>
        </div>
      </div>

      {pdfError && (
        <div className="p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-xl text-xs">
          {pdfError}
        </div>
      )}

      {/* Interactive Photo Landmark Canvas Overlay (Photo Only) */}
      {!isVideo && previewImageUrl && (
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">OpenCV / MediaPipe Visual Landmark Overlay</CardTitle>
              <p className="text-xs text-slate-500 mt-0.5">
                Pose skeleton (blue), Hand landmarks (violet), Eye/Iris geometry (green/red), YOLO Person (teal) & Objects (amber)
              </p>
            </div>
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className="text-xs font-semibold px-3 py-1.5 rounded-lg border border-slate-300 bg-slate-50 hover:bg-slate-100"
            >
              {showOverlay ? 'Hide Landmarks' : 'Show Landmarks'}
            </button>
          </CardHeader>
          <CardContent className="flex justify-center bg-slate-950/95 rounded-b-2xl p-4">
            <canvas
              ref={canvasRef}
              className="max-h-[420px] max-w-full rounded-lg border border-slate-700 object-contain"
            />
          </CardContent>
        </Card>
      )}

      {/* Observation Cards Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* 1. Image / Video Quality */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-teal-600" />
              <span>1. Image / Video Technical Quality (OpenCV)</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            <MetricRow label="Composite Quality Score" value={analysis.data_quality_score} />
            <MetricRow label="Quality Rating" value={media.media_quality_status} />
            <MetricRow
              label="Resolution"
              value={
                (media.resolution_width || iq.resolution_width) && (media.resolution_height || iq.resolution_height)
                  ? `${media.resolution_width || iq.resolution_width} x ${media.resolution_height || iq.resolution_height}`
                  : iq.resolution
              }
            />
            <MetricRow label="Sharpness (Laplacian Var)" value={iq.mean_laplacian_sharpness ?? iq.laplacian_variance_sharpness} />
            <MetricRow label="Lighting Status" value={iq.lighting_status} />
            <MetricRow label="Brightness (Mean Luminance)" value={iq.mean_luminance ?? iq.mean_brightness} />
            <MetricRow label="Contrast (RMS)" value={iq.rms_contrast} />
            {isVideo && (
              <>
                <MetricRow label="Duration" value={iq.duration_seconds ?? media.duration_seconds} unit="sec" />
                <MetricRow label="FPS" value={iq.fps ?? media.fps} />
                <MetricRow label="Readable Frames" value={iq.readable_frame_count} />
                <MetricRow label="Sampled Frames Analyzed" value={iq.sampled_frames_count} />
                <MetricRow label="Skipped / Corrupted Frames" value={`${iq.skipped_frame_count ?? 0} skipped / ${iq.corrupted_frame_count ?? 0} corrupted`} />
              </>
            )}
          </CardContent>
        </Card>

        {/* 2. Pose Landmarks */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <Activity className="w-4 h-4 text-sky-600" />
              <span>2. Body Pose Landmarks (MediaPipe 33-Point)</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isVideo ? (
              <>
                <MetricRow label="Frames With Pose Detected" value={poseSummary.detected_frames ?? mpose.pose_detected_frames} />
                <MetricRow label="Pose Detection Coverage" value={poseSummary.detection_coverage_percent ?? mpose.pose_coverage_percent} unit="%" />
                <MetricRow label="Mean Pose Speed" value={mpose.mean_pose_speed} unit="norm/s" />
                <MetricRow label="Mean Pose Acceleration" value={mpose.mean_pose_acceleration} unit="norm/s²" />
                <MetricRow label="Speed Variability (Std)" value={mpose.movement_variability_std} unit="norm/s" />
                <MetricRow label="Active Pose Movement Duration" value={mpose.pose_active_movement_duration} unit="sec" />
              </>
            ) : (
              <>
                <MetricRow label="Pose Landmarks Detected" value={mpose.pose_detected} />
                <MetricRow label="Landmarks Localized" value={mpose.landmarks_detected_count !== undefined ? `${mpose.landmarks_detected_count} / 33` : null} />
                <MetricRow label="Mean Visibility Confidence" value={mpose.mean_visibility} />
                <MetricRow label="Mean Presence Confidence" value={mpose.mean_presence} />
                <MetricRow label="Temporal Movement Dynamics" value={null} />
              </>
            )}
          </CardContent>
        </Card>

        {/* 3. Hand Landmarks & Movement */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <Hand className="w-4 h-4 text-violet-600" />
              <span>3. Hand Landmarks & Movement (MediaPipe 21-Point)</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isVideo ? (
              <>
                <MetricRow label="Frames With Hands Detected" value={handSummary.detected_frames} />
                <MetricRow label="Total Hand Instances" value={handSummary.total_hands_detected} />
                <MetricRow label="Hand Active Movement Duration" value={gesture.hand_active_movement_duration} unit="sec" />
                <MetricRow label="Hand Movement Episodes" value={gesture.hand_movement_episode_count} />
                <MetricRow label="Observed Hand Frequency" value={gesture.hand_movement_frequency_hz} unit="Hz" />
                <MetricRow
                  label="Handedness Counts (L / R)"
                  value={
                    handSummary.handedness
                      ? `${handSummary.handedness.left_detections ?? 0} L / ${handSummary.handedness.right_detections ?? 0} R`
                      : null
                  }
                />
              </>
            ) : (
              <>
                <MetricRow label="Hands Detected" value={gesture.hands_detected} />
                <MetricRow label="Detected Hand Count" value={gesture.hand_count} />
                <MetricRow
                  label="Detected Handedness"
                  value={(gesture.handedness_summary || []).length > 0 ? gesture.handedness_summary.join(', ') : null}
                />
                <MetricRow label="Temporal Frequency & Duration" value={null} />
              </>
            )}
          </CardContent>
        </Card>

        {/* 4. Eye & Iris + Relative Gaze + Head Movement */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <Eye className="w-4 h-4 text-emerald-600" />
              <span>4. Eye / Iris, Relative Gaze & Head Movement</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isVideo ? (
              <>
                <MetricRow label="Face Landmarker Coverage" value={eyeSummary.face_detection_coverage_percent} unit="%" />
                <MetricRow label="Iris Landmark Coverage" value={eyeSummary.iris_detection_coverage_percent} unit="%" />
                <MetricRow label="Mean Horizontal Gaze Ratio" value={eyeSummary.mean_horizontal_ratio} />
                <MetricRow label="Mean Vertical Gaze Ratio" value={eyeSummary.mean_vertical_ratio} />
                <MetricRow label="Mean Gaze Change Velocity" value={gazeDynamics.mean_gaze_velocity_per_sec} unit="norm/s" />
                <MetricRow label="Fixation-Like Windows" value={gazeDynamics.fixation_like_periods_count} />
                <MetricRow label="Rapid Gaze Shifts" value={gazeDynamics.rapid_gaze_shifts_count} />
                <MetricRow
                  label="Mean Head Angular Speed"
                  value={headMotion?.mean_head_angular_speed_deg_per_sec?.value}
                  unit="deg/s"
                />
              </>
            ) : (
              <>
                <MetricRow label="Face Landmarks Detected" value={gaze.face_detected} />
                <MetricRow label="Iris Landmarks Detected" value={gaze.iris_detected} />
                <MetricRow label="Relative Gaze Direction" value={gaze.relative_gaze_direction} />
                <MetricRow label="Horizontal Gaze Ratio" value={gaze.binocular_horizontal_ratio} />
                <MetricRow label="Vertical Gaze Ratio" value={gaze.binocular_vertical_ratio} />
                <MetricRow
                  label="Head Pose (Yaw / Pitch / Roll)"
                  value={
                    gaze.head_pose
                      ? `${gaze.head_pose.yaw_deg}° / ${gaze.head_pose.pitch_deg}° / ${gaze.head_pose.roll_deg}°`
                      : null
                  }
                />
              </>
            )}
            <p className="mt-2.5 text-[11px] text-slate-500 bg-slate-50 p-2 rounded-lg border border-slate-200">
              Webcam eye/iris coordinates are geometric approximations only — NOT clinical infrared eye tracking, and do not evaluate emotion, attention disorders, or autism.
            </p>
          </CardContent>
        </Card>

        {/* 5. Person & Object Tracking */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <Box className="w-4 h-4 text-amber-600" />
              <span>5. Person & Object Tracking (YOLO11n)</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isVideo ? (
              <>
                <MetricRow label="Unique Person Tracks" value={personSummary.unique_track_count ?? joint.persons_detected_count} />
                <MetricRow label="Person Coverage" value={personSummary.detection_coverage_percent} unit="%" />
                <MetricRow label="Unique Object Tracks" value={objectSummary.unique_track_count ?? joint.unique_object_tracks} />
                <MetricRow
                  label="Detected Object Categories"
                  value={(joint.object_categories_detected || []).length > 0 ? joint.object_categories_detected.join(', ') : null}
                />
                <MetricRow
                  label="Mean Object Track Continuity"
                  value={objTemporal?.mean_track_continuity_ratio?.value}
                />
              </>
            ) : (
              <>
                <MetricRow label="Persons Localized" value={personSummary.count ?? joint.persons_detected_count} />
                <MetricRow label="Non-Person Objects Localized" value={objectSummary.count ?? joint.objects_detected_count} />
                <MetricRow
                  label="Object Categories"
                  value={
                    Object.keys(objectSummary.detected_categories || {}).length > 0
                      ? Object.keys(objectSummary.detected_categories).join(', ')
                      : null
                  }
                />
              </>
            )}
            <p className="mt-2.5 text-[11px] text-slate-500">
              General YOLO object categories indicate scene items only and are never treated as clinical findings.
            </p>
          </CardContent>
        </Card>

        {/* 6. Temporal Movement Features & Completeness */}
        <Card>
          <CardHeader>
            <CardTitle className="text-sm flex items-center gap-2">
              <Clock className="w-4 h-4 text-indigo-600" />
              <span>6. Temporal Feature Completeness</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {isVideo ? (
              <>
                {completenessPct !== null ? (
                  <div>
                    <div className="flex justify-between text-xs font-semibold mb-1">
                      <span>Valid Temporal Domain Completeness</span>
                      <span>{completenessPct}%</span>
                    </div>
                    <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-teal-600 rounded-full transition-all"
                        style={{ width: `${Math.max(0, Math.min(100, completenessPct))}%` }}
                      />
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 italic">Completeness breakdown unavailable.</p>
                )}

                <MetricRow label="Pose Temporal Valid" value={featureValidity.pose_features_valid} />
                <MetricRow label="Hand Temporal Valid" value={featureValidity.hand_features_valid} />
                <MetricRow label="Head Motion Valid" value={featureValidity.head_motion_valid} />
                <MetricRow label="Gaze Temporal Valid" value={featureValidity.gaze_features_valid} />
                <MetricRow label="Object Tracking Valid" value={featureValidity.object_tracking_valid} />
              </>
            ) : (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                  Static Photograph Notice: Temporal metrics require multi-frame video recording and cannot be extracted from a photo.
                </p>
                <ul className="text-xs text-slate-600 list-disc pl-4 space-y-1">
                  {(iq.non_extractable_temporal_metrics || []).map((item: string, idx: number) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* 7. Missing Observations & Limitations */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-600" />
            <span>7. Missing Observations, Tracking Gaps & Measurement Limitations</span>
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 text-xs text-slate-700">
          {isVideo ? (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                <span className="text-[11px] font-bold text-slate-500 uppercase">Missing Pose Frames</span>
                <p className="text-base font-bold text-slate-900 mt-0.5">
                  {formatMetric(missingDataSummary.missing_pose_frames)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                <span className="text-[11px] font-bold text-slate-500 uppercase">Missing Hand Frames</span>
                <p className="text-base font-bold text-slate-900 mt-0.5">
                  {formatMetric(missingDataSummary.missing_hand_frames)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 rounded-xl border border-slate-200">
                <span className="text-[11px] font-bold text-slate-500 uppercase">Missing Iris Frames</span>
                <p className="text-base font-bold text-slate-900 mt-0.5">
                  {formatMetric(missingDataSummary.missing_iris_frames)}
                </p>
              </div>
            </div>
          ) : (
            <div>
              <p className="font-semibold text-slate-800 mb-1">Missing Detectors in Uploaded Photo:</p>
              {(iq.missing_observations || []).length > 0 ? (
                <ul className="list-disc pl-4 space-y-1 text-slate-600">
                  {iq.missing_observations.map((m: string, idx: number) => (
                    <li key={idx}>{m}</li>
                  ))}
                </ul>
              ) : (
                <p className="text-emerald-700">All primary static detectors localized targets.</p>
              )}
            </div>
          )}

          {(featureValidity.insufficient_data_reasons || []).length > 0 && (
            <div className="p-3 bg-amber-50 border border-amber-200 rounded-xl">
              <p className="font-bold text-amber-900 mb-1">Insufficient Data Notes:</p>
              <ul className="list-disc pl-4 space-y-0.5 text-amber-900">
                {featureValidity.insufficient_data_reasons.map((r: string, i: number) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          )}

          <p className="text-slate-600 leading-relaxed whitespace-pre-line border-t border-slate-100 pt-2.5">
            {analysis.limitations_summary || 'Standard monocular computer-vision limitations apply.'}
          </p>
        </CardContent>
      </Card>

      {/* 8. Safeguards & Mandatory Non-Diagnostic Disclaimer */}
      <div className="p-5 rounded-2xl bg-amber-50 border border-amber-300 space-y-2.5">
        <div className="flex items-center gap-2 text-amber-950 font-extrabold text-sm">
          <ShieldCheck className="w-5 h-5 text-amber-700 shrink-0" />
          <span>Clinical Safeguard & Non-Diagnostic Notice</span>
        </div>
        <p className="text-xs text-amber-900 leading-relaxed font-medium">
          {MANDATORY_DISCLAIMER}
        </p>
        <p className="text-xs text-amber-800">
          <strong>Guidance:</strong> {analysis.clinical_recommendation}
        </p>
      </div>
    </div>
  );
};
