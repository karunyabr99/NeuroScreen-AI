import { LandmarkOverlaysPayload } from '../../types';

export interface DrawOverlaysOptions {
  showPose?: boolean;
  showHands?: boolean;
  showEyesAndIris?: boolean;
  showObjects?: boolean;
}

/**
 * Shared canvas renderer for real OpenCV/MediaPipe Pose (33-pt), Hand (21-pt),
 * Eye contour / Iris center landmarks, and YOLO11n Person & Object bounding boxes.
 */
export function drawLandmarkOverlaysOnCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  overlays: LandmarkOverlaysPayload,
  opts: DrawOverlaysOptions = {}
): void {
  const {
    showPose = true,
    showHands = true,
    showEyesAndIris = true,
    showObjects = true,
  } = opts;

  if (showObjects) {
    (overlays.persons || []).forEach((p) => {
      const [x1, y1, x2, y2] = p.bbox_normalized;
      ctx.strokeStyle = '#0d9488';
      ctx.lineWidth = Math.max(2, width * 0.004);
      ctx.strokeRect(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height);
      ctx.fillStyle = '#0d9488';
      ctx.font = `bold ${Math.max(11, Math.round(width * 0.022))}px sans-serif`;
      ctx.fillText(`person ${(p.confidence * 100).toFixed(0)}%`, x1 * width + 4, Math.max(14, y1 * height - 4));
    });

    (overlays.objects || []).forEach((o) => {
      const [x1, y1, x2, y2] = o.bbox_normalized;
      ctx.strokeStyle = '#d97706';
      ctx.lineWidth = Math.max(2, width * 0.004);
      ctx.strokeRect(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height);
      ctx.fillStyle = '#d97706';
      ctx.font = `bold ${Math.max(11, Math.round(width * 0.022))}px sans-serif`;
      ctx.fillText(`${o.label} ${(o.confidence * 100).toFixed(0)}%`, x1 * width + 4, Math.max(14, y1 * height - 4));
    });
  }

  if (showPose && (overlays.pose_points || []).length > 0) {
    const posePts = overlays.pose_points;
    ctx.strokeStyle = '#0284c7';
    ctx.lineWidth = Math.max(1.5, width * 0.003);
    (overlays.pose_connections || []).forEach(([a, b]) => {
      const pa = posePts[a];
      const pb = posePts[b];
      if (pa && pb && (pa.visibility ?? 1) > 0.25 && (pb.visibility ?? 1) > 0.25) {
        ctx.beginPath();
        ctx.moveTo(pa.x * width, pa.y * height);
        ctx.lineTo(pb.x * width, pb.y * height);
        ctx.stroke();
      }
    });
    ctx.fillStyle = '#38bdf8';
    posePts.forEach((pt) => {
      if ((pt.visibility ?? 1) > 0.25) {
        ctx.beginPath();
        ctx.arc(pt.x * width, pt.y * height, Math.max(2.5, width * 0.005), 0, 2 * Math.PI);
        ctx.fill();
      }
    });
  }

  if (showHands) {
    (overlays.hands || []).forEach((hand) => {
      const pts = hand.landmarks || [];
      ctx.strokeStyle = '#7c3aed';
      ctx.lineWidth = Math.max(1.5, width * 0.003);
      (overlays.hand_connections || []).forEach(([a, b]) => {
        const pa = pts[a];
        const pb = pts[b];
        if (pa && pb) {
          ctx.beginPath();
          ctx.moveTo(pa.x * width, pa.y * height);
          ctx.lineTo(pb.x * width, pb.y * height);
          ctx.stroke();
        }
      });
      ctx.fillStyle = '#a78bfa';
      pts.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(pt.x * width, pt.y * height, Math.max(2.5, width * 0.0045), 0, 2 * Math.PI);
        ctx.fill();
      });
    });
  }

  if (showEyesAndIris) {
    ctx.fillStyle = '#10b981';
    [...(overlays.left_eye_contour || []), ...(overlays.right_eye_contour || [])].forEach((pt) => {
      ctx.beginPath();
      ctx.arc(pt.x * width, pt.y * height, Math.max(2, width * 0.0035), 0, 2 * Math.PI);
      ctx.fill();
    });
    ctx.fillStyle = '#f43f5e';
    [overlays.left_iris_centre, overlays.right_iris_centre].forEach((center) => {
      if (center) {
        ctx.beginPath();
        ctx.arc(center.x * width, center.y * height, Math.max(3.5, width * 0.0065), 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    });
  }
}
