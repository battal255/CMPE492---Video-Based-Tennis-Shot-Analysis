r"""
label_shots.py - Tenis vuruslarini videodan etiketleme araci
Kullanim:  python label_shots.py data\raw\VIDEO.mp4 [baslangic_dakika]
Her etiket ANINDA labels.csv dosyasina yazilir (otomatik kayit).

Tuslar:
  SPACE : oynat / duraklat
  d / a : 1 kare ileri / geri
  l / j : 1 saniye ileri / geri
  f     : forehand   (yakin oyuncunun topa temas ettigi kare)
  b     : backhand
  s     : serve
  n     : vurus yok  (oyuncu bekliyor / kosuyor - "idle" ornegi)
  u     : son etiketi geri al
  q     : kaydet ve cik
"""
import csv
import os
import sys

import cv2

LABELS = {ord("f"): "forehand", ord("b"): "backhand", ord("s"): "serve", ord("n"): "idle"}
OUT = os.path.join("data", "annotations", "labels.csv")
MAX_W = 1280


def main():
    if len(sys.argv) < 2:
        sys.exit("Kullanim: python label_shots.py data\\raw\\VIDEO.mp4")
    path = sys.argv[1]
    vid = os.path.basename(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Video acilamadi: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    delay = max(1, int(1000 / fps))
    steps = {ord("d"): 1, ord("a"): -1, ord("l"): int(fps), ord("j"): -int(fps)}

    def read_at(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        return f if ok else None

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if not os.path.exists(OUT):
        with open(OUT, "w", newline="") as fh:
            csv.writer(fh).writerow(["video", "frame", "time_s", "label"])

    def save_all(rows):
        # bu videonun eski satirlarini koru, bu oturumdakileri guncel haliyle yaz
        with open(OUT, newline="") as fh:
            old = list(csv.reader(fh))
        header, body = old[0], old[1:]
        body = [r for r in body if r not in session_old]
        with open(OUT, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(header)
            wr.writerows(body)
            wr.writerows([[str(c) for c in r] for r in rows])

    session_old = []
    start = int(float(sys.argv[2]) * 60 * fps) if len(sys.argv) > 2 else 0
    start = min(max(0, start), total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Ilk kare okunamadi.")
    idx, paused, rows = start, True, []

    cv2.namedWindow("label", cv2.WINDOW_NORMAL)
    while True:
        disp = frame.copy()
        h, w = disp.shape[:2]
        if w > MAX_W:
            disp = cv2.resize(disp, (MAX_W, int(h * MAX_W / w)))
        info = f"{vid}  kare {idx}/{total}  t={idx / fps:.2f}s  etiket={len(rows)}"
        if paused:
            info += "  [DURAKLADI]"
        cv2.putText(disp, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if rows:
            cv2.putText(disp, f"son: {rows[-1][3]} @ {rows[-1][1]}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("label", disp)

        key = cv2.waitKey(0 if paused else delay) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in LABELS:
            rows.append((vid, idx, round(idx / fps, 3), LABELS[key]))
            save_all(rows)
            session_old = [[str(c) for c in r] for r in rows]
            print(f"+ {LABELS[key]:8s} kare {idx}  (kaydedildi)")
        elif key == ord("u") and rows:
            print(f"- geri alindi: {rows.pop()}")
            save_all(rows)
            session_old = [[str(c) for c in r] for r in rows]
        elif key in steps:
            idx = min(max(0, idx + steps[key]), total - 1)
            f = read_at(idx)
            if f is not None:
                frame = f
            continue

        if not paused:
            ok, f = cap.read()
            if ok:
                frame, idx = f, idx + 1
            else:
                paused = True

    cap.release()
    cv2.destroyAllWindows()

    counts = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    print(f"\nBu oturumda {len(rows)} etiket -> {OUT}  |  kaldigin dakika: {idx / fps / 60:.1f}")
    print("Bu videodaki dagilim:", counts)


if __name__ == "__main__":
    main()
