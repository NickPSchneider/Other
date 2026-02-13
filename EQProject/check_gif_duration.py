from PIL import Image

path = "overlay_eq.gif"
im = Image.open(path)

n = getattr(im, "n_frames", 1)
total_ms = 0
durations = []

for i in range(n):
    im.seek(i)
    d = im.info.get("duration", 0)  # ms
    durations.append(d)
    total_ms += d

print("Frames:", n)
print("Per-frame duration (ms):", durations[0] if durations else None)
print("Total duration (s):", total_ms / 1000)