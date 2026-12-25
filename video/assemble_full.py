import json, os, subprocess
BASE = os.path.dirname(os.path.abspath(__file__))
meta = json.load(open(os.path.join(BASE, "assets/vo/meta_full.json")))
tl = json.load(open(os.path.join(BASE, "assets/timeline_full.json"))) if os.path.exists(os.path.join(BASE,"assets/timeline_full.json")) else None
# recompute starts same as renderer
starts, t = [], 0.4
for m in meta:
    starts.append(t); t += m["dur"]/1.06 + 0.15
total = t + 3.0
print("total", total)
inputs, filters = [], []
for i, m in enumerate(meta):
    inputs += ["-i", os.path.join(BASE, m["file"])]
    filters.append(f"[{i}:a]atempo=1.06,adelay={int(starts[i]*1000)}:all=1[a{i}]")
filters.append("".join(f"[a{i}]" for i in range(len(meta))) +
               f"amix=inputs={len(meta)}:normalize=0,apad,atrim=0:{total:.3f}[vo]")
cmd = ["ffmpeg","-y","-v","error"] + inputs + ["-filter_complex",";".join(filters),
       "-map","[vo]","-c:a","aac","-b:a","160k", os.path.join(BASE,"assets/vo-track-full.m4a")]
subprocess.run(cmd, check=True)
# mux + loudnorm
raw = os.path.join(BASE, "untilhome-demo-full-raw.mp4")
out = os.path.join(BASE, "untilhome-demo-full.mp4")
subprocess.run(["ffmpeg","-y","-v","error","-i",raw,"-i",os.path.join(BASE,"assets/vo-track-full.m4a"),
  "-map","0:v","-map","1:a","-c:v","copy","-af","loudnorm=I=-14:TP=-1.5:LRA=11",
  "-c:a","aac","-b:a","160k","-movflags","+faststart","-shortest",out], check=True)
# preview 480
subprocess.run(["ffmpeg","-y","-v","error","-i",out,"-vf","scale=854:480","-c:v","libx264",
  "-profile:v","baseline","-level","3.1","-pix_fmt","yuv420p","-crf","28","-preset","medium",
  "-c:a","aac","-b:a","96k","-movflags","+faststart",
  os.path.join(BASE,"untilhome-demo-full-preview480.mp4")], check=True)
print("done")
