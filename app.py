"""Webcam background removal with custom backgrounds.

Run:  python app.py [--camera 0] [--width 1280] [--height 720]
Keys: S = snapshot | R = start/stop recording | M = toggle mask view | Q/Esc = quit
"""
import argparse
import os
import shutil
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser

import cv2
import numpy as np
from PIL import Image, ImageTk

from segmenter import ENGINES, make_segmenter
from backgrounds import (SUPPORTED, IMAGE_EXT, VIDEO_EXT, load_background, composite,
                         BlurBG, ColorBG, TransparentBG)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LIBRARY_DIR = os.path.join(ROOT_DIR, "backgrounds_library")
CAPTURE_DIR = os.path.join(ROOT_DIR, "captures")
MAX_DISPLAY_W = 960


class App:
    def __init__(self, root: tk.Tk, cam: int, width: int, height: int):
        self.root = root
        root.title("Webcam Background Remover")
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.cap = cv2.VideoCapture(cam)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            messagebox.showerror("Camera", f"Could not open camera index {cam}")
            root.destroy()
            raise SystemExit(1)

        self.seg = None
        self.items = []            # list[(label, Background | None)]
        self.writer = None
        self.last_out = self.last_mask = self.last_frame = self.last_fg = None
        self._fps_t, self._fps_n, self.fps = time.monotonic(), 0, 0.0

        self._build_ui()
        self._set_engine(ENGINES[0])
        self._add_builtin_backgrounds()
        self._load_library()
        self.listbox.selection_set(1)  # default: Blur
        self.loop()

    # ---------------- UI ----------------
    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.video = ttk.Label(self.root)
        self.video.grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

        panel = ttk.Frame(self.root, padding=8)
        panel.grid(row=0, column=1, sticky="ns")

        ttk.Label(panel, text="Backgrounds", font=("", 11, "bold")).pack(anchor="w")
        lb_frame = ttk.Frame(panel)
        lb_frame.pack(fill="both", expand=True, pady=(4, 6))
        self.listbox = tk.Listbox(lb_frame, width=32, height=14, exportselection=False)
        sb = ttk.Scrollbar(lb_frame, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.seg and self.seg.reset())

        row = ttk.Frame(panel); row.pack(fill="x")
        ttk.Button(row, text="Upload…", command=self.upload).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Colour…", command=self.pick_color).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(row, text="Remove", command=self.remove_selected).pack(side="left", expand=True, fill="x")

        ttk.Separator(panel).pack(fill="x", pady=8)
        ttk.Label(panel, text="Engine", font=("", 11, "bold")).pack(anchor="w")
        self.engine_var = tk.StringVar(value=ENGINES[0])
        cb = ttk.Combobox(panel, textvariable=self.engine_var, values=ENGINES, state="readonly")
        cb.pack(fill="x", pady=(2, 6))
        cb.bind("<<ComboboxSelected>>", lambda e: self._set_engine(self.engine_var.get()))

        self.detail = self._slider(panel, "RVM detail (higher = finer edges)", 0.1, 1.0, 0.4)
        self.threshold = self._slider(panel, "Mask threshold (MediaPipe)", 0.1, 0.9, 0.5)
        self.feather = self._slider(panel, "Edge feather (px)", 0, 15, 0)
        self.smooth = self._slider(panel, "Temporal smoothing (MediaPipe)", 0.0, 0.9, 0.4)
        self.blur = self._slider(panel, "Blur strength", 1, 30, 12)
        self.refine = tk.BooleanVar(value=True)
        ttk.Checkbutton(panel, text="Edge refine (guided filter)", variable=self.refine).pack(anchor="w")

        ttk.Separator(panel).pack(fill="x", pady=8)
        self.mirror = tk.BooleanVar(value=True)
        self.show_mask = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Mirror camera", variable=self.mirror).pack(anchor="w")
        ttk.Checkbutton(panel, text="Show mask (M)", variable=self.show_mask).pack(anchor="w")

        row = ttk.Frame(panel); row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Snapshot (S)", command=self.snapshot).pack(side="left", expand=True, fill="x")
        self.rec_btn = ttk.Button(row, text="Record (R)", command=self.toggle_record)
        self.rec_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.status = ttk.Label(panel, text="", foreground="gray")
        self.status.pack(anchor="w", pady=(8, 0))

        self.root.bind("<Key>", self._on_key)

    def _slider(self, parent, label, lo, hi, init):
        var = tk.DoubleVar(value=init)
        txt = ttk.Label(parent)
        txt.pack(anchor="w")
        fmt = (lambda v: f"{label}: {float(v):.2f}") if hi <= 1 else (lambda v: f"{label}: {int(float(v))}")
        txt.configure(text=fmt(init))
        ttk.Scale(parent, from_=lo, to=hi, variable=var,
                  command=lambda v: txt.configure(text=fmt(v))).pack(fill="x")
        return var

    def _on_key(self, e):
        k = e.keysym.lower()
        if k == "s": self.snapshot()
        elif k == "r": self.toggle_record()
        elif k == "m": self.show_mask.set(not self.show_mask.get())
        elif k in ("q", "escape"): self.quit()

    # ---------------- backgrounds ----------------
    def _add_item(self, label, bg, select=False):
        self.items.append((label, bg))
        self.listbox.insert("end", label)
        if select:
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set("end")
            self.listbox.see("end")
            self.seg.reset()

    def _add_builtin_backgrounds(self):
        self._add_item("◌ Original (no removal)", None)
        self._add_item("◌ Blur", BlurBG(lambda: self.blur.get()))
        self._add_item("◌ Green screen", ColorBG((64, 177, 0), "Green screen"))
        self._add_item("◌ White", ColorBG((255, 255, 255), "White"))
        self._add_item("◌ Transparent (PNG export)", TransparentBG())

    def _load_library(self):
        os.makedirs(LIBRARY_DIR, exist_ok=True)
        for f in sorted(os.listdir(LIBRARY_DIR)):
            p = os.path.join(LIBRARY_DIR, f)
            try:
                self._add_item(f"▣ {f}", load_background(p))
            except Exception as ex:
                print(f"[library] skipped {f}: {ex}")

    def upload(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED))
        paths = filedialog.askopenfilenames(
            title="Choose background image(s) / video(s)",
            filetypes=[("Images & videos", exts),
                       ("Images", " ".join(f"*{e}" for e in sorted(IMAGE_EXT))),
                       ("Videos / GIFs", " ".join(f"*{e}" for e in sorted(VIDEO_EXT))),
                       ("All files", "*.*")])
        errors = []
        for src in paths:
            dst = self._unique_path(os.path.join(LIBRARY_DIR, os.path.basename(src)))
            try:
                shutil.copy2(src, dst)
                self._add_item(f"▣ {os.path.basename(dst)}", load_background(dst), select=True)
            except Exception as ex:
                if os.path.exists(dst):
                    os.remove(dst)
                errors.append(str(ex))
        if errors:
            messagebox.showwarning("Upload", "\n".join(errors))

    def pick_color(self):
        rgb, _ = colorchooser.askcolor(title="Background colour")
        if rgb:
            r, g, b = map(int, rgb)
            self._add_item(f"◌ Colour #{r:02x}{g:02x}{b:02x}", ColorBG((b, g, r)), select=True)

    def remove_selected(self):
        idx = self._selected_index()
        label, bg = self.items[idx]
        if bg is None or not getattr(bg, "uploaded", False):
            messagebox.showinfo("Remove", "Built-in backgrounds can't be removed.")
            return
        if not messagebox.askyesno("Remove", f"Remove '{bg.name}' from the library?"):
            return
        bg.release()
        try:
            os.remove(bg.path)
        except OSError:
            pass
        del self.items[idx]
        self.listbox.delete(idx)
        self.listbox.selection_set(max(0, idx - 1))

    @staticmethod
    def _unique_path(p):
        base, ext = os.path.splitext(p)
        i = 1
        while os.path.exists(p):
            p = f"{base}_{i}{ext}"
            i += 1
        return p

    def _selected_index(self):
        sel = self.listbox.curselection()
        return sel[0] if sel else 0

    # ---------------- engine ----------------
    def _set_engine(self, name):
        self.status.configure(text=f"Loading {name}… (first run downloads the model)")
        self.root.update_idletasks()
        try:
            new = make_segmenter(name)
        except Exception as ex:
            messagebox.showwarning("Engine", f"Could not load '{name}':\n{ex}\n\nFalling back.")
            if self.seg is not None:
                self.engine_var.set(self._engine_name)
                return
            name = ENGINES[-1]
            new = make_segmenter(name)
            self.engine_var.set(name)
        if self.seg is not None:
            self.seg.close()
        self.seg, self._engine_name = new, name
        extra = f" [{new.provider}]" if hasattr(new, "provider") else ""
        self.status.configure(text=f"{name}{extra}")

    # ---------------- processing ----------------
    def process(self, frame):
        _, bg = self.items[self._selected_index()]
        self.last_fg = frame
        if bg is None:
            return frame, None
        mask, fg = self.seg(frame,
                            threshold=float(self.threshold.get()),
                            feather=int(self.feather.get()),
                            smoothing=float(self.smooth.get()),
                            refine=bool(self.refine.get()),
                            detail=float(self.detail.get()))
        if fg is not None:
            self.last_fg = fg
        return composite(self.last_fg, bg.frame(frame), mask), mask

    def loop(self):
        ok, frame = self.cap.read()
        if ok:
            if self.mirror.get():
                frame = cv2.flip(frame, 1)
            out, mask = self.process(frame)
            self.last_frame, self.last_out, self.last_mask = frame, out, mask

            if self.writer is not None:
                self.writer.write(out)

            view = out
            if self.show_mask.get() and mask is not None:
                view = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            self._show(view)
            self._tick_fps()
        self.root.after(1, self.loop)

    def _show(self, bgr):
        h, w = bgr.shape[:2]
        if w > MAX_DISPLAY_W:
            bgr = cv2.resize(bgr, (MAX_DISPLAY_W, int(h * MAX_DISPLAY_W / w)), interpolation=cv2.INTER_AREA)
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.video.configure(image=img)
        self.video.image = img

    def _tick_fps(self):
        self._fps_n += 1
        now = time.monotonic()
        if now - self._fps_t >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
            rec = "  ● REC" if self.writer else ""
            self.status.configure(text=f"{self.fps:.1f} FPS{rec}")

    # ---------------- capture ----------------
    def snapshot(self):
        if self.last_out is None:
            return
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        _, bg = self.items[self._selected_index()]
        path = os.path.join(CAPTURE_DIR, f"snap_{stamp}.png")
        if isinstance(bg, TransparentBG) and self.last_mask is not None:
            bgra = cv2.cvtColor(self.last_fg, cv2.COLOR_BGR2BGRA)
            bgra[..., 3] = (self.last_mask * 255).astype(np.uint8)
            cv2.imwrite(path, bgra)
        else:
            cv2.imwrite(path, self.last_out)
        self.status.configure(text=f"Saved {os.path.basename(path)}")

    def toggle_record(self):
        if self.writer is None:
            if self.last_out is None:
                return
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            h, w = self.last_out.shape[:2]
            path = os.path.join(CAPTURE_DIR, f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
            fps = self.fps if self.fps > 1 else 20
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.rec_btn.configure(text="Stop (R)")
            self._rec_path = path
        else:
            self.writer.release()
            self.writer = None
            self.rec_btn.configure(text="Record (R)")
            self.status.configure(text=f"Saved {os.path.basename(self._rec_path)}")

    def quit(self):
        if self.writer is not None:
            self.writer.release()
        for _, bg in self.items:
            if bg is not None:
                bg.release()
        self.cap.release()
        if self.seg is not None:
            self.seg.close()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    root = tk.Tk()
    App(root, args.camera, args.width, args.height)
    root.mainloop()


if __name__ == "__main__":
    main()
