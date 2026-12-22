"""Update only the four files required by the Review edition filter."""
from datetime import datetime
from pathlib import Path
import shutil

FILES = ["app.py", "contact_filter.py", "static/review.js", "static/lens.css"]


def install(target):
    source = Path(__file__).resolve().parent
    target = Path(target).resolve()
    if target == source:
        raise ValueError("Yeni klasoru degil, onceki analizlerin bulundugu eski TennisLens klasorunu sec.")
    if not all((target/f).is_file() for f in ["app.py","static/review.js","insights.py","data/tennislens.db"]):
        raise ValueError("Onceki TennisLens Review klasorunu sec. Icinde Baslat.bat ve data olmali.")
    if "def run_pipeline(mid" not in (target/"app.py").read_text(encoding="utf-8"):
        raise ValueError("Surum uyumsuz.")
    backup = target/"backups"/datetime.now().strftime("before_filter_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    for name in FILES:
        if (target/name).exists():
            (backup/name).parent.mkdir(exist_ok=True)
            shutil.copy2(target/name,backup/name)
    changed=[]
    try:
        for name in FILES:
            changed.append(name)
            shutil.copy2(source/name,target/name)
    except Exception:
        for name in changed:
            if (backup/name).is_file():
                shutil.copy2(backup/name,target/name)
            else:
                (target/name).unlink(missing_ok=True)
        raise
    return backup


if __name__=="__main__":
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root=tk.Tk()
    root.withdraw()
    path=filedialog.askdirectory(title="Eski TennisLens klasorunu sec (Baslat.bat dosyasinin bulundugu yer)")
    if path:
        try:
            backup=install(path)
        except Exception as error:
            messagebox.showerror("TennisLens",str(error))
            raise SystemExit(1)
        messagebox.showinfo("TennisLens",f"Guncelleme tamamlandi. Eski klasorundeki Baslat.bat dosyasini ac. Mac sayfasinda Filter false hits dugmesine bas.\n\nYedek konumu\n{backup}")
