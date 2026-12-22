r"""
app.py - TennisLens: tenis maci analiz arayuzu (yerel web uygulamasi, Flask + SQLite).

Calistir:   python app.py      ->  tarayicida  http://127.0.0.1:5000

Sayfalar:
  /              Mac listesi (veritabani)
  /new           Yeni analiz: video, oyuncular, baskin el, aralik, (istege bagli) MCP referansi
  /calibrate/ID  Videonun karesinde kortun 4 dis kosesine tikla
  /match/ID      Durum, istatistikler, dogruluk, taktik oneriler, grafikler

Arka planda sirayla calisan adimlar (bu klasordeki scriptler):
  track_players.py -> shots_2p.py -> eval_mcp.py (referans varsa) -> analyze.py
"""
import csv
import math
import unicodedata
import uuid
from pathlib import Path
from insights import profiles, REVIEW_THRESHOLD
import glob
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

import cv2
from flask import Flask, Response, abort, redirect, render_template_string, request, send_file

ROOT = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(ROOT, "data", "tennislens.db")
MATCH_DIR = os.path.join(ROOT, "outputs", "matches")
app = Flask(__name__)

# ------------------------------------------------------------------ veritabani
SCHEMA = """CREATE TABLE IF NOT EXISTS matches(
  id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, video TEXT, p1 TEXT, p2 TEXT,
  hand1 TEXT, hand2 TEXT, start REAL, dur REAL, ref TEXT, first_point INTEGER,
  calib_time REAL, status TEXT, step TEXT, created TEXT, summary TEXT, eval TEXT,
  n_shots INTEGER, n_rallies INTEGER)"""


def db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def get(mid):
    with db() as con:
        r = con.execute("SELECT * FROM matches WHERE id=?", (mid,)).fetchone()
    if r is None:
        abort(404)
    return dict(r)


def update(mid, **kw):
    with db() as con:
        con.execute(f"UPDATE matches SET {', '.join(k + '=?' for k in kw)} WHERE id=?",
                    (*kw.values(), mid))


# ------------------------------------------------------------------ arka plan isi
def run_pipeline(mid, source=None):
    m = get(mid)
    md = os.path.join(MATCH_DIR, str(mid))
    os.makedirs(md, exist_ok=True)
    log = open(os.path.join(md, "log.txt"), "w", encoding="utf-8")
    base = os.path.splitext(os.path.basename(m["video"]))[0]
    py = sys.executable
    job = os.path.join(md, "work")
    os.makedirs(job, exist_ok=True)

    def step(name, args):
        update(mid, step=name)
        log.write(f"\n===== {name} =====\n$ {' '.join(args)}\n")
        log.flush()
        p = subprocess.run([py, "-X", "utf8", "-u"] + args, cwd=ROOT, env={**os.environ, "PYTHONUTF8":"1"}, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            raise RuntimeError(f"{name} basarisiz (log.txt)")

    try:
        update(mid, status="running")
        if source is None:
            step("1/4 Tracking players", [
                "track_players.py", m["video"], "--start", str(m["start"]), "--dur", str(m["dur"]),
                "--p1", m["p1"], "--p2", m["p2"], "--calib", os.path.join(md, "calib.json"),
                "--calib-time", str(m["calib_time"]), "--no-preview", "--output-dir", job])
            step("2/4 Detecting shots", [
                "shots_2p.py", os.path.join(job, f"{base}_tracks.npz"), m["video"],
                "--hand1", m["hand1"], "--hand2", m["hand2"], "--changeover", "20", "--output-dir", job])
            shots = os.path.join(md, f"m{mid}_shots.csv")
            shutil.copy(os.path.join(job, f"{base}_shots.csv"), shots)
            shutil.copy(os.path.join(job, f"{base}_overlay.json"), os.path.join(md, "overlay.json"))
        else:
            from contact_filter import apply_filter
            update(mid, step="Checking contact motion")
            old = Path(MATCH_DIR) / str(source)
            shots = os.path.join(md, f"m{mid}_shots.csv")
            kept, total = apply_filter(old/f"m{source}_shots.csv",
                                       old/"work"/f"{base}_pose.npz",
                                       old/"work"/f"{base}_tracks.npz",
                                       shots, Path(md)/"audit.csv")
            shutil.copy(old/"overlay.json", Path(md)/"overlay.json")
            log.write(f"Retained {kept} of {total} contacts.\n")
            if not kept:
                update(mid,status="done",step="No supported contacts",n_shots=0,n_rallies=0,
                       summary="All candidates excluded. Review the original events and audit file.")
                return
        ev = None
        if m["ref"]:
            step("3/4 Evaluating vs. match chart", [
                "eval_mcp.py", shots, m["ref"], "--first-point", str(m["first_point"] or 1)])
            ev = os.path.join(md, f"m{mid}_eval.txt")
        args = ["analyze.py", "--shots", shots, "--players", m["p1"], m["p2"]]
        if m["ref"]:
            args += ["--ref", m["ref"], "--eval", ev]
        step("4/4 Building report", args)
        summ = open(os.path.join(ROOT, "outputs", "analysis", f"m{mid}", "summary.txt"),
                    encoding="utf-8").read()
        rl = re.search(r"Detected rallies: (\d+), shots: (\d+)", summ)
        update(mid, status="done", step="finished", summary=summ,
               eval=open(ev, encoding="utf-8").read() if ev else "",
               n_rallies=int(rl.group(1)) if rl else None, n_shots=int(rl.group(2)) if rl else None)
    except Exception as e:                                  # noqa: BLE001
        update(mid, status="error", step=str(e))
    finally:
        log.close()


# ------------------------------------------------------------------ sablon
BASE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="stylesheet" href="/static/lens.css"><title>TennisLens</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui;background:#f4f6f2;color:#16302b}
header{background:#14392f;color:#fff;padding:14px 0}header div,main{width:min(1100px,94%);margin:auto}
header b{font-size:22px}header a{color:#d6f36b;margin-left:18px;text-decoration:none}
main{padding:22px 0}.card{background:#fff;border:1px solid #e1e8e2;border-radius:14px;padding:20px;margin-bottom:16px}
table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #e6ece7;text-align:left}
th{background:#eef3ec}a{color:#1d6b55}.btn,button{background:#14392f;color:#fff;border:0;border-radius:9px;
padding:10px 16px;font:inherit;cursor:pointer;text-decoration:none;display:inline-block}
input,select{font:inherit;padding:8px;border:1px solid #cbd7cf;border-radius:8px;width:100%}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}label{font-size:13px;color:#4c6259}
.pill{padding:3px 10px;border-radius:20px;background:#def0c2;font-size:13px}.err{background:#fbd9d0}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}.metrics div{background:#eef4ec;border-radius:10px;padding:12px}
.metrics b{display:block;font-size:24px}img{max-width:100%;border:1px solid #e1e8e2;border-radius:10px;margin:6px 0}
pre{background:#f2f5f1;padding:12px;border-radius:10px;white-space:pre-wrap}canvas{max-width:100%;cursor:crosshair;border-radius:10px}
</style></head><body><header><div><b>&#127934; TennisLens</b><a href="/">Matches</a><a href="/new">New analysis</a></div></header>
<main>{% block body %}{% endblock %}</main></body></html>"""


@app.template_filter("clock")
def clock(minutes):
    seconds = round(minutes * 60)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def page(body, **ctx):
    return render_template_string(BASE.replace("{% block body %}{% endblock %}", body), **ctx)


# ------------------------------------------------------------------ sayfalar
@app.route("/")
def index():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM matches ORDER BY id DESC")]
    return page("""<div class="card"><h2>Matches</h2>
<table><tr><th>#</th><th>Match</th><th>Players</th><th>Segment</th><th>Rallies</th><th>Shots</th><th>Status</th></tr>
{% for m in rows %}<tr><td>{{m.id}}</td><td><a href="/match/{{m.id}}">{{m.title}}</a></td>
<td>{{m.p1}} vs {{m.p2}}</td><td>{{m.start|clock}} – {{(m.start+m.dur)|clock}}</td><td>{{m.n_rallies if m.n_rallies is not none else '-'}}</td>
<td>{{m.n_shots if m.n_shots is not none else '-'}}</td><td><span class="pill {{'err' if m.status=='error'}}">{{m.status}}</span></td></tr>
{% else %}<tr><td colspan=7>No matches yet. <a href="/new">Start a new analysis</a>.</td></tr>{% endfor %}
</table></div>""", rows=rows)


def canonical(name):
    return "".join(c for c in unicodedata.normalize("NFKD", name.casefold().replace("ı", "i")) if c.isalnum())


def media_path(v):
    p = (Path(ROOT) / v).resolve()
    if p.parent != (Path(ROOT) / "data" / "raw").resolve() or p.suffix.lower() != ".mp4" or not p.is_file():
        abort(404)
    return p


@app.route("/new", methods=["GET", "POST"])
def new():
    if request.method == "POST":
        f = request.form
        video = f.get("video", "")
        up = request.files.get("upload")
        def invalid(reason):
            return page('<div class="card"><h2>Check match details</h2><p>{{reason}}</p><a href="/new">Back to setup</a></div>', reason=reason), 400
        p1, p2 = f.get("p1", "").strip(), f.get("p2", "").strip()
        if not all(map(canonical, (p1,p2))) or canonical(p1) == canonical(p2) or any(n.startswith(("-", "=", "+", "@")) for n in (p1,p2)):
            return invalid("Enter two distinct player names.")
        try:
            start, dur = float(f["start"]), float(f["dur"])
            first = int(f.get("first_point") or 1)
            if not (math.isfinite(start+dur) and start >= 0 and dur > 0 and first > 0):
                raise ValueError
        except (KeyError, ValueError):
            return invalid("Enter a valid segment and starting point.")
        ref = f.get("ref") or ""
        if ref:
            if ref not in [os.path.relpath(x,ROOT) for x in glob.glob(os.path.join(ROOT,"data","mcp_*.csv"))]:
                return invalid("Choose an available chart.")
            with open(os.path.join(ROOT,ref),encoding="utf-8-sig") as fp:
                chart = list(csv.DictReader(fp))
            roster = {canonical(row["player"]):row["player"] for row in chart}
            if {canonical(p1),canonical(p2)} != set(roster):
                return invalid("The chart belongs to " + " and ".join(roster.values()) + ". Check the names or choose no chart.")
            p1, p2 = roster[canonical(p1)], roster[canonical(p2)]
            if first > max(int(row["point"]) for row in chart):
                return invalid("The first point is outside this chart.")
        uploaded = bool(up and up.filename)
        if uploaded:
            if not up.filename.lower().endswith(".mp4"):
                return invalid("Choose an MP4 video.")
            os.makedirs(os.path.join(ROOT, "data", "raw"), exist_ok=True)
            video = os.path.join("data","raw",re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(up.filename).stem).strip("_")[:45] + "_" + uuid.uuid4().hex[:14] + ".mp4")
            up.save(os.path.join(ROOT,video))
        if not video:
            return invalid("Select a saved video or upload an MP4.")
        path = media_path(video)
        cap = cv2.VideoCapture(str(path))
        length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
        ok = cap.read()[0]
        cap.release()
        if not ok or length <= start*60 or not math.isfinite(length):
            if uploaded:
                path.unlink(missing_ok=True)
            return invalid("Cannot read this video or the starting time is past its end.")
        dur = min(dur, length/60-start)
        if dur * 60 < 0.5:
            if uploaded:
                path.unlink(missing_ok=True)
            return invalid("Choose at least half a second of footage.")
        with db() as con:
            cur = con.execute(
                "INSERT INTO matches(title,video,p1,p2,hand1,hand2,start,dur,ref,first_point,"
                "calib_time,status,step,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f["title"], video, p1, p2, f["hand1"], f["hand2"], start,
                 dur, ref, first,
                 float(f["start"]), "calibrate", "waiting for court calibration",
                 time.strftime("%Y-%m-%d %H:%M")))
            mid = cur.lastrowid
        return redirect(f"/calibrate/{mid}")
    videos = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "data", "raw", "*.mp4")))
    with db() as con:
        titles = {row["video"]:row["title"] for row in con.execute("SELECT video, title FROM matches ORDER BY id")}
    refs = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "data", "mcp_*.csv")))
    return page("""<div class="card"><h2>New analysis</h2>
<form method="post" enctype="multipart/form-data"><div class="grid">
<div><label>Match title</label><input name="title" required placeholder="2024 Barcelona Final"></div>
<div><label>Video (data/raw) or upload</label><select name="video"><option value="">Upload a new MP4 below</option>{% for v in videos %}<option value="{{v}}">{{titles.get(v,v)}} · {{v}}</option>{% endfor %}</select>
<input type="file" name="upload" accept="video/mp4"></div>
<div><label>Player NEAR the camera at the start</label><input name="p1" required></div>
<div><label>Player FAR from the camera at the start</label><input name="p2" required></div>
<div><label>Near player's hand</label><select name="hand1"><option value="R">Right</option><option value="L">Left</option></select></div>
<div><label>Far player's hand</label><select name="hand2"><option value="R">Right</option><option value="L">Left</option></select></div>
<div><label>Start (minute)</label><input name="start" type="number" step="any" min="0" value="0"></div>
<div><label>Duration (minutes)</label><input name="dur" type="number" step="any" min="0.01" value="10"></div>
<div><label>Match chart for evaluation (optional)</label><select name="ref"><option value="">- none -</option>
{% for r in refs %}<option>{{r}}</option>{% endfor %}</select></div>
<div><label>First point in the segment (for the chart)</label><input name="first_point" type="number" value="1"></div>
</div><p class="hint">Leave the chart empty for video-only analysis. Select a matching chart only for reference metrics and full-match error profiles. Use an MP4 with audio and a clear view from behind the baseline.</p><p><button>Next: calibrate court &rarr;</button></p></form></div>""", videos=videos, refs=refs, titles=titles)


@app.route("/frame/<int:mid>")
def frame(mid):
    m = get(mid)
    t = float(request.args.get("t", m["calib_time"]))
    cap = cv2.VideoCapture(os.path.join(ROOT, m["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 60 * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    ok, img = cap.read()
    cap.release()
    if not ok:
        abort(404)
    return Response(cv2.imencode(".jpg", img)[1].tobytes(), mimetype="image/jpeg")


@app.route("/calibrate/<int:mid>", methods=["GET", "POST"])
def calibrate(mid):
    m = get(mid)
    if request.method == "POST":
        pts = json.loads(request.form["pts"] or "[]")
        if not (isinstance(pts, list) and len(pts) == 4 and all(isinstance(p, list) and len(p) == 2 for p in pts)):
            return "Please click the 4 court corners before starting.", 400
        if m["status"] not in ("calibrate", "error"):
            return redirect(f"/match/{mid}")
        if not all(isinstance(x,(int,float)) and math.isfinite(x) for pair in pts for x in pair):
            return "Invalid corners", 400
        import numpy as np
        corners = np.array(pts,dtype=np.float32)
        if not cv2.isContourConvex(corners) or cv2.contourArea(corners,oriented=True) < 100 or pts[0][0]>=pts[1][0] or pts[0][1]>=pts[3][1]:
            return "Check the four corners and click them in the indicated order.", 400
        md = os.path.join(MATCH_DIR, str(mid))
        os.makedirs(md, exist_ok=True)
        json.dump({"corners": pts}, open(os.path.join(md, "calib.json"), "w"))
        update(mid, calib_time=float(request.form["t"]), status="queued", step="starting")
        threading.Thread(target=run_pipeline, args=(mid,), daemon=True).start()
        return redirect(f"/match/{mid}")
    return page("""<div class="card"><h2>Court calibration: {{m.title}}</h2>
<p>Click the 4 <b>outer (doubles) corners</b> in this order: <b>far-left, far-right, near-right, near-left</b>.
Pick a frame where the full court is visible.</p>
<p><label>Frame time (minute)</label> <input id="t" type="number" step="any" min="0" value="{{m.calib_time}}" style="width:120px">
<button type="button" onclick="load()">Show frame</button> <button type="button" id="resetbtn">Reset</button></p>
<canvas id="c"></canvas>
<form method="post" id="calform">
<input type="hidden" name="pts" id="ptsfield"><input type="hidden" name="t" id="tt">
<p><button>Start analysis &rarr;</button> <span id="msg"></span></p></form></div>
<script>
const names=['far-left','far-right','near-right','near-left'];let cps=[],img=new Image(),c=document.getElementById('c'),x=c.getContext('2d');
let frameTime=null;
img.onerror=()=>{frameTime=null;document.getElementById('msg').textContent='Cannot open this frame. Check the time.'};
function load(){cps=[];frameTime=document.getElementById('t').value;img.src='/frame/{{m.id}}?t='+document.getElementById('t').value+'&r='+Math.random()}
img.onload=()=>{c.width=img.width;c.height=img.height;draw()};
document.getElementById('calform').addEventListener('submit',e=>{if(frameTime!==document.getElementById('t').value){e.preventDefault();alert('Load the new frame and mark its corners.');return}if(cps.length<4){alert('Click 4 corners');e.preventDefault();return}
document.getElementById('ptsfield').value=JSON.stringify(cps);document.getElementById('tt').value=document.getElementById('t').value});
function draw(){x.drawImage(img,0,0);x.strokeStyle='#7CFC00';x.lineWidth=2;x.beginPath();
cps.forEach((p,i)=>{i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1])});if(cps.length==4)x.closePath();x.stroke();
cps.forEach((p,i)=>{x.fillStyle='red';x.beginPath();x.arc(p[0],p[1],5,0,7);x.fill();x.fillText(names[i],p[0]+7,p[1]-7)});
document.getElementById('msg').textContent=cps.length<4?'Next: '+names[cps.length]:'Ready'}
c.onclick=e=>{if(cps.length>=4)return;const r=c.getBoundingClientRect();
cps.push([Math.round((e.clientX-r.left)*c.width/r.width),Math.round((e.clientY-r.top)*c.height/r.height)]);draw()};
document.getElementById('resetbtn').onclick=()=>{cps=[];draw()};
load();
</script>""", m=m)


def parse_eval(txt):
    out = {}
    for k, pat in {"F1": r"Detection F1\s*= %([\d.]+)", "Recall": r"duyarlilik \d+/\d+ = %([\d.]+)",
                   "Precision": r"kesinlik \d+/\d+ = %([\d.]+)",
                   "Both correct": r"Oyuncu [+] tur\s*: \d+/\d+ = %([\d.]+)",
                   "Hitter": r"Oyuncu dogru\s*: \d+/\d+ = %([\d.]+)",
                   "Shot type": r"Tur dogru\s*: \d+/\d+ = %([\d.]+)"}.items():
        mm = re.search(pat, txt or "")
        if mm:
            out[k] = mm.group(1)
    mm = re.search(r"serve\s+(\d+)\s+(\d+)\s+(\d+)", txt or "")
    if mm:
        a, b, c = map(int, mm.groups())
        out["Serve"] = f"{100 * a / max(1, a + b + c):.1f}"
    return out


@app.route("/media/<int:mid>")
def media(mid):
    return send_file(media_path(get(mid)["video"]), mimetype="video/mp4", conditional=True)


def can_filter(m):
    root = Path(MATCH_DIR)/str(m["id"])
    base = Path(m["video"]).stem
    return m["status"]=="done" and all(f.is_file() for f in [
        root/"overlay.json", root/f"m{m['id']}_shots.csv",
        root/"work"/(base+"_pose.npz"),root/"work"/(base+"_tracks.npz")])


@app.post("/filter/<int:mid>")
def refilter(mid):
    original=get(mid)
    if not can_filter(original):
        return "The original analysis and saved poses are required.",400
    with db() as con:
        cur=con.execute("""INSERT INTO matches
            (title,video,p1,p2,hand1,hand2,start,dur,ref,first_point,calib_time,status,step,created)
            SELECT title || ' · Filtered',video,p1,p2,hand1,hand2,start,dur,ref,first_point,calib_time,
            'queued','Checking motion',? FROM matches WHERE id=?""",(time.strftime("%Y-%m-%d %H:%M"),mid))
        new_id=cur.lastrowid
    root=Path(MATCH_DIR)/str(new_id)
    root.mkdir(parents=True,exist_ok=True)
    (root/"source.txt").write_text(str(mid),encoding="ascii")
    threading.Thread(target=run_pipeline,args=(new_id,mid),daemon=True).start()
    return redirect(f"/match/{new_id}")


@app.route("/match/<int:mid>")
def match(mid):
    m = get(mid)
    ad = os.path.join(ROOT, "outputs", "analysis", f"m{mid}")
    imgs = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ad, "*.png")))]
    recs = ""
    if m["summary"] and "## Tactical recommendations" in m["summary"]:
        recs = m["summary"].split("## Tactical recommendations", 1)[1].strip()
    logf = os.path.join(MATCH_DIR, str(mid), "log.txt")
    tail = ""
    if m["status"] in ("running", "queued", "error") and os.path.exists(logf):
        tail = open(logf, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
        tail = "\n".join([ln for ln in tail.splitlines() if ln.strip()][-8:])
    shots, cards = [], []
    path = Path(MATCH_DIR) / str(mid) / f"m{mid}_shots.csv"
    if m["status"] == "done" and path.is_file():
        with path.open(encoding="utf-8-sig") as fh:
            shots = list(csv.DictReader(fh))
        cards = profiles(shots, [m["p1"],m["p2"]])
    root=path.parent
    parent=int((root/"source.txt").read_text(encoding="ascii")) if (root/"source.txt").exists() else None
    audit=[]
    if m["status"]=="done" and (root/"audit.csv").exists():
        with (root/"audit.csv").open(encoding="utf-8") as fh:
            audit=list(csv.DictReader(fh))
    return page("""{% if m.status in ['running','queued'] %}<meta http-equiv="refresh" content="5">{% endif %}
<div class="card"><h2>{{m.title}}</h2><p>{{m.p1}} vs {{m.p2}} &middot; {{m.start|clock}} – {{(m.start+m.dur)|clock}} &middot;
<span class="pill {{'err' if m.status=='error'}}">{{m.status}}</span> {{m.step}}</p>
{% if eligible %}
<form method="post" action="/filter/{{m.id}}" onsubmit="this.querySelector('button').disabled=true" class="filter-panel">
<button type="submit" >Filter false hits</button>
<p>Check the assigned player's motion using saved poses. Creates a separate result and keeps this original. Some real contacts may also be removed.</p>
</form>
{% endif %}
{% if parent %}<p><a href="/match/{{parent}}">← Original analysis</a></p>{% endif %}
{% if audit %}<div class="filter-panel"><b>{{audit|length}} candidates → {{shots|length}} kept · {{(audit|length)-(shots|length)}} excluded</b>
<a href="/files/{{m.id}}/audit.csv">Download filter decisions</a>
<details><summary>Excluded contacts</summary>
<table><tr><th>Time</th><th>Player</th><th>Original</th><th>Reason</th></tr>
{% for e in audit if e.result=='excluded' %}<tr><td>{% if shots %}<button type="button" data-seek="{{e.time}}">{{e.time}} s</button>{% else %}{{e.time}} s{% endif %}</td><td>{{e.player}}</td><td>{{e.original}}</td><td>{{e.reason}}</td></tr>{% endfor %}</table>
</details></div>{% endif %}
{% if tail %}<pre>{{tail}}</pre>{% endif %}
{% if m.status=='error' and not parent %}<p><a class="btn" href="/calibrate/{{m.id}}">Calibrate again &amp; retry</a></p>{% endif %}
{% if shots %}{% include 'review.html' %}{% endif %}
{% if ev %}<h3>Chart alignment · estimated metrics</h3><p>F1 combines detection precision and recall. Hitter and type scores use matched shots only. Alignment uses player and type agreement, so these scores can be optimistic.</p><div class="metrics">
{% for k,v in ev.items() %}<div>{{k}}<b>{{v}}%</b></div>{% endfor %}</div>{% endif %}
{% if m.summary and not shots %}<h3>Summary</h3><pre>{{m.summary.split('## Tactical')[0]}}</pre>{% endif %}
{% if recs %}<h3>Opponent advice · full MCP chart</h3><pre>{{recs}}</pre>{% endif %}
{% if m.status=='done' %}<p><a class="btn" href="/files/{{m.id}}/m{{m.id}}_shots.csv">Download shots CSV</a>
{% if ev %}<a class="btn" href="/files/{{m.id}}/m{{m.id}}_eval.txt">Alignment details</a>{% endif %}
{% if shots %}<a class="btn" href="/report/{{m.id}}" target="_blank">Open full report</a>{% endif %}</p>{% endif %}</div>
{% for i in imgs %}<div class="card"><img src="/img/{{m.id}}/{{i}}"></div>{% endfor %}""",
                eligible=can_filter(m), parent=parent, audit=audit, m=m, ev=parse_eval(m["eval"]), recs=recs, imgs=imgs, tail=tail, shots=shots, cards=cards, threshold=REVIEW_THRESHOLD)


@app.route("/img/<int:mid>/<name>")
def img(mid, name):
    p = os.path.join(ROOT, "outputs", "analysis", f"m{mid}", os.path.basename(name))
    return send_file(p) if os.path.exists(p) else abort(404)


@app.route("/report/<int:mid>")
def report(mid):
    p = os.path.join(ROOT, "outputs", "analysis", f"m{mid}", "report.html")
    if not os.path.exists(p):
        abort(404)
    html = open(p, encoding="utf-8").read()
    return re.sub(r"src='([^']+\.png)'", lambda mm: f"src='/img/{mid}/{mm.group(1)}'", html)


@app.route("/files/<int:mid>/<name>")
def files(mid, name):
    if name not in ("overlay.json", "audit.csv", f"m{mid}_shots.csv", f"m{mid}_eval.txt"):
        abort(404)
    p = os.path.join(MATCH_DIR, str(mid), os.path.basename(name))
    return send_file(p, as_attachment=True) if os.path.exists(p) else abort(404)


if __name__ == "__main__":
    print("TennisLens -> http://127.0.0.1:5000")
    app.run(debug=False, threaded=True)
