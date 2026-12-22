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
def run_pipeline(mid):
    m = get(mid)
    md = os.path.join(MATCH_DIR, str(mid))
    os.makedirs(md, exist_ok=True)
    log = open(os.path.join(md, "log.txt"), "w", encoding="utf-8")
    base = os.path.splitext(os.path.basename(m["video"]))[0]
    py = sys.executable

    def step(name, args):
        update(mid, step=name)
        log.write(f"\n===== {name} =====\n$ {' '.join(args)}\n")
        log.flush()
        p = subprocess.run([py] + args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode != 0:
            raise RuntimeError(f"{name} basarisiz (log.txt)")

    try:
        update(mid, status="running")
        step("1/4 Tracking players", [
            "track_players.py", m["video"], "--start", str(m["start"]), "--dur", str(m["dur"]),
            "--p1", m["p1"], "--p2", m["p2"], "--calib", os.path.join(md, "calib.json"),
            "--calib-time", str(m["calib_time"]), "--no-preview"])
        step("2/4 Detecting shots", [
            "shots_2p.py", os.path.join("outputs", "track", f"{base}_tracks.npz"), m["video"],
            "--hand1", m["hand1"], "--hand2", m["hand2"], "--changeover", "20"])
        shots = os.path.join(md, f"m{mid}_shots.csv")
        shutil.copy(os.path.join(ROOT, "outputs", "shots", f"{base}_shots.csv"), shots)
        ev = None
        if m["ref"]:
            step("3/4 Evaluating vs. match chart", [
                "eval_mcp.py", shots, m["ref"], "--first-point", str(m["first_point"] or 1)])
            ev = os.path.join(md, f"m{mid}_eval.txt")
        args = ["analyze.py", "--shots", shots]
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
BASE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>TennisLens</title>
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
<td>{{m.p1}} vs {{m.p2}}</td><td>{{m.start}}-{{m.start+m.dur}} min</td><td>{{m.n_rallies or '-'}}</td>
<td>{{m.n_shots or '-'}}</td><td><span class="pill {{'err' if m.status=='error'}}">{{m.status}}</span></td></tr>
{% else %}<tr><td colspan=7>No matches yet. <a href="/new">Start a new analysis</a>.</td></tr>{% endfor %}
</table></div>""", rows=rows)


@app.route("/new", methods=["GET", "POST"])
def new():
    if request.method == "POST":
        f = request.form
        video = f["video"]
        up = request.files.get("upload")
        if up and up.filename:
            os.makedirs(os.path.join(ROOT, "data", "raw"), exist_ok=True)
            video = os.path.join("data", "raw", os.path.basename(up.filename))
            up.save(os.path.join(ROOT, video))
        with db() as con:
            cur = con.execute(
                "INSERT INTO matches(title,video,p1,p2,hand1,hand2,start,dur,ref,first_point,"
                "calib_time,status,step,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f["title"], video, f["p1"], f["p2"], f["hand1"], f["hand2"], float(f["start"]),
                 float(f["dur"]), f.get("ref") or "", int(f.get("first_point") or 1),
                 float(f["start"]), "calibrate", "waiting for court calibration",
                 time.strftime("%Y-%m-%d %H:%M")))
            mid = cur.lastrowid
        return redirect(f"/calibrate/{mid}")
    videos = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "data", "raw", "*.mp4")))
    refs = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "data", "mcp_*.csv")))
    return page("""<div class="card"><h2>New analysis</h2>
<form method="post" enctype="multipart/form-data"><div class="grid">
<div><label>Match title</label><input name="title" required placeholder="2024 Barcelona Final"></div>
<div><label>Video (data/raw) or upload</label><select name="video">{% for v in videos %}<option>{{v}}</option>{% endfor %}</select>
<input type="file" name="upload" accept="video/mp4"></div>
<div><label>Player NEAR the camera at the start</label><input name="p1" required></div>
<div><label>Player FAR from the camera at the start</label><input name="p2" required></div>
<div><label>Near player's hand</label><select name="hand1"><option value="R">Right</option><option value="L">Left</option></select></div>
<div><label>Far player's hand</label><select name="hand2"><option value="R">Right</option><option value="L">Left</option></select></div>
<div><label>Start (minute)</label><input name="start" type="number" step="0.05" value="0"></div>
<div><label>Duration (minutes)</label><input name="dur" type="number" step="0.5" value="10"></div>
<div><label>Match chart for accuracy (optional)</label><select name="ref"><option value="">- none -</option>
{% for r in refs %}<option>{{r}}</option>{% endfor %}</select></div>
<div><label>First point in the segment (for the chart)</label><input name="first_point" type="number" value="1"></div>
</div><p><button>Next: calibrate court &rarr;</button></p></form></div>""", videos=videos, refs=refs)


@app.route("/frame/<int:mid>")
def frame(mid):
    m = get(mid)
    t = float(request.args.get("t", m["calib_time"]))
    cap = cv2.VideoCapture(os.path.join(ROOT, m["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 60 * (cap.get(cv2.CAP_PROP_FPS) or 30)))
    ok, img = cap.read()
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
        md = os.path.join(MATCH_DIR, str(mid))
        os.makedirs(md, exist_ok=True)
        json.dump({"corners": pts}, open(os.path.join(md, "calib.json"), "w"))
        update(mid, calib_time=float(request.form["t"]), status="queued", step="starting")
        threading.Thread(target=run_pipeline, args=(mid,), daemon=True).start()
        return redirect(f"/match/{mid}")
    return page("""<div class="card"><h2>Court calibration: {{m.title}}</h2>
<p>Click the 4 <b>outer (doubles) corners</b> in this order: <b>far-left, far-right, near-right, near-left</b>.
Pick a frame where the full court is visible.</p>
<p><label>Frame time (minute)</label> <input id="t" type="number" step="0.05" value="{{m.calib_time}}" style="width:120px">
<button type="button" onclick="load()">Show frame</button> <button type="button" id="resetbtn">Reset</button></p>
<canvas id="c"></canvas>
<form method="post" id="calform">
<input type="hidden" name="pts" id="ptsfield"><input type="hidden" name="t" id="tt">
<p><button>Start analysis &rarr;</button> <span id="msg"></span></p></form></div>
<script>
const names=['far-left','far-right','near-right','near-left'];let cps=[],img=new Image(),c=document.getElementById('c'),x=c.getContext('2d');
function load(){img.src='/frame/{{m.id}}?t='+document.getElementById('t').value+'&r='+Math.random()}
img.onload=()=>{c.width=img.width;c.height=img.height;draw()};
document.getElementById('calform').addEventListener('submit',e=>{if(cps.length<4){alert('Click 4 corners');e.preventDefault();return}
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
    for k, pat in {"Recall": r"duyarlilik \d+/\d+ = %([\d.]+)",
                   "Precision": r"kesinlik \d+/\d+ = %([\d.]+)",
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
    return page("""{% if m.status in ['running','queued'] %}<meta http-equiv="refresh" content="5">{% endif %}
<div class="card"><h2>{{m.title}}</h2><p>{{m.p1}} vs {{m.p2}} &middot; {{m.start}}-{{m.start+m.dur}} min &middot;
<span class="pill {{'err' if m.status=='error'}}">{{m.status}}</span> {{m.step}}</p>
{% if tail %}<pre>{{tail}}</pre>{% endif %}
{% if m.status=='error' %}<p><a class="btn" href="/calibrate/{{m.id}}">Calibrate again &amp; retry</a></p>{% endif %}
{% if ev %}<h3>Accuracy vs. Match Charting Project</h3><div class="metrics">
{% for k,v in ev.items() %}<div>{{k}}<b>{{v}}%</b></div>{% endfor %}</div>{% endif %}
{% if m.summary %}<h3>Summary</h3><pre>{{m.summary.split('## Tactical')[0]}}</pre>{% endif %}
{% if recs %}<h3>Tactical recommendations</h3><pre>{{recs}}</pre>{% endif %}
{% if m.status=='done' %}<p><a class="btn" href="/files/{{m.id}}/m{{m.id}}_shots.csv">Download shots CSV</a>
<a class="btn" href="/report/{{m.id}}" target="_blank">Open full report</a></p>{% endif %}</div>
{% for i in imgs %}<div class="card"><img src="/img/{{m.id}}/{{i}}"></div>{% endfor %}""",
                m=m, ev=parse_eval(m["eval"]), recs=recs, imgs=imgs, tail=tail)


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
    p = os.path.join(MATCH_DIR, str(mid), os.path.basename(name))
    return send_file(p, as_attachment=True) if os.path.exists(p) else abort(404)


if __name__ == "__main__":
    print("TennisLens -> http://127.0.0.1:5000")
    app.run(debug=False, threaded=True)
