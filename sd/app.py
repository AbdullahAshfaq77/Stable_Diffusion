"""Small desktop interface for the local Stable Diffusion checkpoint."""

import math
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data" / "v1-5-pruned-emaonly.ckpt"
CAT_IMAGE = ROOT / "images" / "cat.jpg"


class Studio:
    def __init__(self, window):
        self.window = window
        window.title("Local Diffusion Studio")
        window.geometry("760x750")
        window.minsize(560, 600)
        self.bg = "#111827"
        self.panel = "#1f2937"
        self.accent = "#67e8f9"
        window.configure(bg=self.bg)
        self.events = queue.Queue()
        self.models = None
        self.tokenizer = None
        self.result = None
        self.photo = None
        self.busy = False
        self.phase = 0
        self.status = tk.StringVar(value="Ready. Enter a prompt to generate.")
        self.reference = tk.BooleanVar(value=False)

        shell = tk.Frame(window, bg=self.bg, padx=22, pady=18)
        shell.pack(fill="both", expand=True)
        tk.Label(shell, text="Local Diffusion Studio", font=("Segoe UI", 23, "bold"),
                 bg=self.bg, fg="white").pack(anchor="w")
        tk.Label(shell, text="Stable Diffusion 1.5 · Local image generation",
                 font=("Segoe UI", 10), bg=self.bg, fg="#9ca3af").pack(anchor="w", pady=(0, 14))
        tk.Label(shell, text="Prompt", bg=self.bg, fg=self.accent,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.prompt = tk.Text(shell, height=3, wrap="word", bg=self.panel, fg="white",
                              insertbackground="white", font=("Segoe UI", 11),
                              relief="flat", padx=10, pady=8)
        self.prompt.pack(fill="x", pady=(5, 8))
        self.prompt.insert("1.0", "A photograph of a tabby kitten, soft natural light, detailed fur")
        tk.Checkbutton(shell, text="Use the provided cat photo as reference",
                       variable=self.reference, bg=self.bg, fg="#d1d5db",
                       activebackground=self.bg, activeforeground="white",
                       selectcolor=self.panel).pack(anchor="w")

        controls = tk.Frame(shell, bg=self.bg)
        controls.pack(fill="x", pady=10)
        self.generate_button = tk.Button(
            controls, text="Generate image", command=self.start, bg=self.accent,
            fg=self.bg, activebackground="#a5f3fc", font=("Segoe UI", 11, "bold"),
            relief="flat", padx=16, pady=7)
        self.generate_button.pack(side="left")
        self.save_button = tk.Button(
            controls, text="Save image", command=self.save, state="disabled",
            bg=self.panel, fg="white", relief="flat", padx=14, pady=7)
        self.save_button.pack(side="left", padx=8)

        self.activity = tk.Canvas(shell, height=12, bg=self.panel, highlightthickness=0)
        self.activity.pack(fill="x")
        tk.Label(shell, textvariable=self.status, bg=self.bg, fg="#cbd5e1",
                 anchor="w", wraplength=650).pack(fill="x", pady=(4, 8))
        self.preview = tk.Label(shell, text="Your generated image will appear here",
                                bg=self.panel, fg="#9ca3af", font=("Segoe UI", 12))
        self.preview.pack(fill="both", expand=True)
        window.after(80, self.animate)
        window.after(100, self.poll)

    def start(self):
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            messagebox.showinfo("Prompt required", "Enter a prompt first.")
            return
        if self.busy:
            return
        self.busy = True
        self.generate_button.configure(state="disabled")
        self.save_button.configure(state="disabled")
        self.status.set("Loading model…" if self.models is None else "Generating…")
        threading.Thread(target=self.generate, args=(prompt, self.reference.get()),
                         daemon=True).start()

    def generate(self, prompt, use_reference):
        try:
            import torch
            import pipeline
            import model_loader
            from transformers import CLIPTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.models is None:
                if not CHECKPOINT.is_file():
                    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
                tokenizer = CLIPTokenizer(vocab_file=str(ROOT / "data" / "vocab.json"),
                                          merges_file=str(ROOT / "data" / "merges.txt"))
                models = model_loader.preload_models_from_standard_weights(CHECKPOINT, "cpu")
                self.tokenizer, self.models = tokenizer, models
            image = None
            if use_reference:
                with Image.open(CAT_IMAGE) as source:
                    image = source.convert("RGB")
            self.events.put(("status", f"Generating on {device}…"))

            def progress(step, total):
                self.events.put(("status", f"Generating on {device} · step {step}/{total}"))

            size = 512 if device == "cuda" else 384
            output = pipeline.generate(
                prompt=prompt, input_image=image, strength=0.4, cfg_scale=5.5,
                n_inference_steps=20, models=self.models, tokenizer=self.tokenizer,
                device=device, idle_device="cpu", width=size, height=size,
                progress_callback=progress, show_progress=False,
            )
            self.events.put(("result", Image.fromarray(output)))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status":
                    self.status.set(value)
                elif kind == "result":
                    self.result = value
                    preview = value.copy()
                    preview.thumbnail((520, 420), Image.Resampling.LANCZOS)
                    self.photo = ImageTk.PhotoImage(preview)
                    self.preview.configure(image=self.photo, text="")
                    self.finish("Image ready. Use Save image to keep it.")
                elif kind == "error":
                    self.finish("Generation failed.")
                    messagebox.showerror("Generation failed", value)
        except queue.Empty:
            pass
        self.window.after(100, self.poll)

    def finish(self, status):
        self.busy = False
        self.generate_button.configure(state="normal")
        self.save_button.configure(state="normal" if self.result is not None else "disabled")
        self.status.set(status)

    def animate(self):
        self.activity.delete("all")
        width = self.activity.winfo_width()
        if self.busy:
            self.phase += 1
            points = []
            for x in range(0, width + 4, 4):
                points.extend((x, 6 + 3 * math.sin(x / 24 - self.phase / 3)))
            if len(points) >= 4:
                self.activity.create_line(*points, fill=self.accent, width=2, smooth=True)
        elif self.result is not None:
            self.activity.create_line(0, 6, width, 6, fill=self.accent, width=2)
        self.window.after(80, self.animate)

    def save(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG image", "*.png")],
            initialdir=str(ROOT / "images"), initialfile="generated.png")
        if path:
            try:
                self.result.save(path, format="PNG")
                self.status.set(f"Saved to {path}")
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc))


if __name__ == "__main__":
    window = tk.Tk()
    Studio(window)
    window.mainloop()
