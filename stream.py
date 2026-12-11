# Open http://169.231.134.162:8000/ in your browser
# calib images [1 3 4 6 8 9 10 11 13 14 15 18]
#
# Usage:  python3 stream.py --calib ocam_model.mat       (center + outline overlays)
#         python3 stream.py --center 521 705             (center overlay only, 0-based ROW COL)
#         python3 stream.py --calib ocam_model.mat --shutter 500000 --gain 8
#
# The overlays are drawn by the browser on top of the video, so they cost the Pi nothing and
# never touch the frames your pipeline sees. Toggle them with the checkboxes or the c / o keys.
import argparse, io, json, socketserver, sys
import numpy as np
from http import server
from threading import Condition
from picamera2 import Picamera2
from picamera2.encoders import JpegEncoder
from picamera2.outputs import FileOutput

W, H = 1456, 1088          # stream size; must match the resolution the lens was calibrated at

parser = argparse.ArgumentParser()
parser.add_argument("--shutter", type=int, default=200000,
                    help="exposure time in microseconds (200000 = 200 ms)")
parser.add_argument("--gain", type=float, default=16.0,
                    help="analogue gain (clamped to the sensor maximum)")
parser.add_argument("--calib", help="ocam_model.mat from OCamCalib (needs SciPy on the Pi)")
parser.add_argument("--center", type=float, nargs=2, metavar=("ROW", "COL"),
                    help="calibrated center as 0-based pixel ROW COL (used if --calib is not given)")
parser.add_argument("--fov", type=float, default=220.0,
                    help="initial FOV for the image-circle outline, in degrees")
args = parser.parse_args()


# --------------------------------------------------------------------------
# Calibration -> overlay parameters
# --------------------------------------------------------------------------
def load_calib(path):
    try:
        from scipy.io import loadmat
    except ImportError:
        sys.exit("Reading a .mat file needs SciPy on the Pi:  sudo apt install python3-scipy\n"
                 "(or skip it and pass the center directly with --center ROW COL)")
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    m = mat.get("ocam_model")
    if m is None and "calib_data" in mat:
        m = getattr(mat["calib_data"], "ocam_model", None)
    if m is None:
        sys.exit(f"{path}: no readable 'ocam_model' (found: {[k for k in mat if not k.startswith('__')]})")
    return dict(ss=np.atleast_1d(m.ss).astype(float),
                xc=float(m.xc) - 1, yc=float(m.yc) - 1,      # MATLAB 1-based -> 0-based pixels
                c=float(m.c), d=float(m.d), e=float(m.e))


def edge_table(ss, lo=60, hi=125):
    """Pixel radius of the cone at each half-angle (degrees off the optical axis).
    Solves ss(rho) = tan(theta) * rho, where theta = half-angle - 90 deg, for one angle at a time."""
    angles, radii = list(range(lo, hi + 1)), []
    for a in angles:
        coef = np.asarray(ss, float)[::-1].copy()            # descending order for np.roots
        coef[-2] -= np.tan(np.radians(a) - np.pi / 2)        # linear term minus tan(theta)
        roots = np.roots(coef)
        real = np.abs(roots.imag) < 1e-6 * np.maximum(1.0, np.abs(roots.real))
        good = roots[real & (roots.real > 0) & (roots.real < 5000)]
        radii.append(round(float(good.real.min()), 2) if len(good) else None)
    return {"angles": angles, "radii": radii}


cfg = {"width": W, "height": H, "fov": args.fov,
       "xc": None, "yc": None, "c": 1.0, "d": 0.0, "e": 0.0, "edge": None}
if args.calib:
    cal = load_calib(args.calib)
    cfg.update(xc=cal["xc"], yc=cal["yc"], c=cal["c"], d=cal["d"], e=cal["e"],
               edge=edge_table(cal["ss"]))
    print(f"Calibrated center: row {cal['xc']:.1f}, col {cal['yc']:.1f} (0-based)")
elif args.center:
    cfg.update(xc=args.center[0], yc=args.center[1])
else:
    print("No --calib or --center given: streaming without overlays.")

PAGE_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Zenith camera</title>
<style>
  body { margin: 0; background: #111; color: #eee; font: 14px/1.4 sans-serif; }
  #bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 22px; padding: 8px 12px; }
  #bar label { cursor: pointer; user-select: none; }
  #wrap { position: relative; width: 100%; }
  #wrap img { display: block; width: 100%; }
  #ov { position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; }
  small, #info { color: #9a9a9a; }
</style></head><body>
<div id="bar">
  <label id="lblCenter"><input type="checkbox" id="showCenter"> Calibrated center <small>(c)</small></label>
  <label id="lblOutline"><input type="checkbox" id="showOutline"> Image-circle outline <small>(o)</small></label>
  <label id="lblFov">Outline FOV <input type="range" id="fov" min="120" max="250" step="1">
    <span id="fovv"></span></label>
  <span id="info"></span>
</div>
<div id="wrap">
  <img src="stream.mjpg" alt="camera stream">
  <svg id="ov" xmlns="http://www.w3.org/2000/svg">
    <polygon id="outlinePoly" fill="none" stroke="#ffd400" stroke-width="2"
             stroke-dasharray="8 6" vector-effect="non-scaling-stroke"/>
    <g id="centerMark" fill="none" stroke="#00ff66" stroke-width="1.5">
      <line id="hline" vector-effect="non-scaling-stroke"/>
      <line id="vline" vector-effect="non-scaling-stroke"/>
      <circle id="ring" r="14" stroke-width="2" vector-effect="non-scaling-stroke"/>
    </g>
  </svg>
</div>
<script>
const CFG = __CFG__;
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
};
const hasCenter = CFG.xc !== null, hasOutline = hasCenter && CFG.edge !== null;

$('ov').setAttribute('viewBox', '0 0 ' + CFG.width + ' ' + CFG.height);   // x = column, y = row

function radiusAt(half) {                       // linear interpolation in the precomputed table
  const a = CFG.edge.angles, r = CFG.edge.radii;
  for (let i = 0; i < a.length - 1; i++) {
    if (half >= a[i] && half <= a[i + 1]) {
      if (r[i] === null || r[i + 1] === null) return null;
      return r[i] + (half - a[i]) / (a[i + 1] - a[i]) * (r[i + 1] - r[i]);
    }
  }
  return null;
}

function drawCenter() {
  $('hline').setAttribute('x1', 0);          $('hline').setAttribute('x2', CFG.width);
  $('hline').setAttribute('y1', CFG.xc);     $('hline').setAttribute('y2', CFG.xc);
  $('vline').setAttribute('x1', CFG.yc);     $('vline').setAttribute('x2', CFG.yc);
  $('vline').setAttribute('y1', 0);          $('vline').setAttribute('y2', CFG.height);
  $('ring').setAttribute('cx', CFG.yc);      $('ring').setAttribute('cy', CFG.xc);
}

function drawOutline() {
  const fov = parseFloat($('fov').value);
  $('fovv').textContent = fov.toFixed(0) + '\\u00b0';
  const R = radiusAt(fov / 2);
  if (R === null) { $('outlinePoly').setAttribute('points', ''); return; }
  const pts = [];
  for (let k = 0; k < 360; k += 2) {            // a circle of radius R, pushed through the affine terms
    const p = k * Math.PI / 180, xs = R * Math.cos(p), ys = R * Math.sin(p);
    const row = xs * CFG.c + ys * CFG.d + CFG.xc;
    const col = xs * CFG.e + ys + CFG.yc;
    pts.push(col.toFixed(1) + ',' + row.toFixed(1));
  }
  $('outlinePoly').setAttribute('points', pts.join(' '));
}

function apply() {
  $('centerMark').style.display = $('showCenter').checked ? '' : 'none';
  $('outlinePoly').style.display = $('showOutline').checked ? '' : 'none';
  store.set('showCenter', $('showCenter').checked ? '1' : '0');
  store.set('showOutline', $('showOutline').checked ? '1' : '0');
  store.set('fov', $('fov').value);
}

$('showCenter').checked = store.get('showCenter', '1') === '1';
$('showOutline').checked = store.get('showOutline', '1') === '1';
$('fov').value = store.get('fov', String(CFG.fov));
if (hasCenter) drawCenter(); else { $('lblCenter').hidden = true; $('centerMark').style.display = 'none'; }
if (hasOutline) drawOutline(); else { $('lblOutline').hidden = true; $('lblFov').hidden = true; }
$('info').textContent = hasCenter
  ? 'Center (row, col) = ' + CFG.xc.toFixed(1) + ', ' + CFG.yc.toFixed(1) + '  \\u00b7  stream ' + CFG.width + '\\u00d7' + CFG.height
  : 'No calibration loaded: overlays unavailable';
apply();

for (const id of ['showCenter', 'showOutline']) $(id).addEventListener('change', apply);
$('fov').addEventListener('input', () => { drawOutline(); apply(); });
document.addEventListener('keydown', e => {
  if (e.key === 'c' && hasCenter) { $('showCenter').click(); }
  if (e.key === 'o' && hasOutline) { $('showOutline').click(); }
});
</script>
</body></html>
"""
PAGE = PAGE_TEMPLATE.replace("__CFG__", json.dumps(cfg))


# --------------------------------------------------------------------------
# MJPEG server
# --------------------------------------------------------------------------
class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()
    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

class Handler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            data = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', len(data))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except Exception:
                pass
        else:
            self.send_error(404)

class Server(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True

picam2 = Picamera2()

# Clamp the requested gain to what the sensor supports.
gain_min, gain_max, _ = picam2.camera_controls["AnalogueGain"]
gain = min(max(args.gain, gain_min), gain_max)

# A frame can't be shorter than its exposure, so the exposure sets the slowest allowed
# framerate: 200 ms exposure -> frame duration 200 ms -> about 5 fps.
# Short exposures stay at the usual 30 fps (33333 us).
frame_us = max(args.shutter, 33333)

picam2.configure(picam2.create_video_configuration(
    main={"size": (W, H)},
    controls={
        "AeEnable": False,                         # manual exposure
        "ExposureTime": args.shutter,              # microseconds
        "AnalogueGain": gain,
        "FrameDurationLimits": (frame_us, frame_us),
    },
))
output = StreamingOutput()
picam2.start_recording(JpegEncoder(), FileOutput(output))

# Confirm the camera actually applied the settings (not just that we asked for them).
md = picam2.capture_metadata()
print(f"Requested: exposure {args.shutter} us, gain {gain:g}, frame {frame_us} us")
print(f"Applied:   exposure {md.get('ExposureTime')} us, gain {md.get('AnalogueGain')}, "
      f"frame {md.get('FrameDuration')} us")

try:
    Server(('', 8000), Handler).serve_forever()
finally:
    picam2.stop_recording()