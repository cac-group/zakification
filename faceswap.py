"""
Face swap pipeline: merge reference faces -> swap onto each candidate -> recombine.

A candidate is a video file, a single image, or a directory of videos.
With no arguments this reproduces the original run: z1-z4 references over clips/.
"""

import os
import sys
import glob
import argparse
import urllib.request
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis

PROJ = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.expanduser("~/.insightface/models/inswapper_128.onnx")
OUT_DIR = os.path.join(PROJ, "swapped")

# Default reference face photos, resolved against PROJ. cv2 reads webp and
# avif directly, so no pre-conversion step is needed. Missing defaults are
# fetched from the public refs repo.
DEFAULT_REFS = ["z1.webp", "z2.jpg", "z3.avif", "z4.jpg"]
REFS_URL = "https://raw.githubusercontent.com/cac-group/zakification/main"

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
WRITABLE_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def fetch_missing_refs(ref_paths):
	"""
	Download the default reference photos that are missing next to the script
	from the public refs repo. User-supplied paths are never auto-fetched.
	"""
	for name in DEFAULT_REFS:
		path = os.path.join(PROJ, name)
		if path not in ref_paths or os.path.exists(path):
			continue
		url = f"{REFS_URL}/{name}"
		print(f"  {name} not found locally, fetching {url}")
		try:
			urllib.request.urlretrieve(url, path)
		except OSError as err:
			sys.exit(f"ERROR: could not fetch {url}: {err}")


def init_models():
	"""Initialize face analysis and swapper models."""
	app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
	app.prepare(ctx_id=0, det_size=(640, 640))
	swapper = insightface.model_zoo.get_model(MODEL_PATH, providers=["CPUExecutionProvider"])
	return app, swapper


def build_master_embedding(app, ref_paths):
	"""
	Extract face embeddings from all reference photos and average them
	into a single master face representation.

	@param ref_paths paths of the reference face photos
	@returns tuple of (master face object with averaged embedding, path of the
	         photo the returned face object came from)
	"""
	embeddings = []
	best_face = None
	best_score = -1
	best_path = None

	for path in ref_paths:
		img = cv2.imread(path)
		if img is None:
			print(f"  WARN: could not read {path}, skipping")
			continue

		faces = app.get(img)
		if not faces:
			print(f"  WARN: no face detected in {path}, skipping")
			continue

		# Pick largest face in image (by bbox area)
		face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
		embeddings.append(face.normed_embedding)

		# Track the face with highest detection score as our source face object
		if face.det_score > best_score:
			best_score = face.det_score
			best_face = face
			best_path = path

		print(f"  {os.path.basename(path)}: face detected (score={face.det_score:.3f})")

	if not embeddings:
		print("ERROR: no faces found in any reference photo")
		sys.exit(1)

	# Average the embeddings and normalize
	avg_embedding = np.mean(embeddings, axis=0)
	avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

	# Assign averaged embedding to best face object for the swapper
	# Face extends dict; normed_embedding is a read-only property derived from 'embedding'
	best_face["embedding"] = avg_embedding

	print(f"  Master face built from {len(embeddings)} photos")
	return best_face, best_path


def swap_image(in_path, out_path, app, swapper, source_face):
	"""Swap every detected face in a single image."""
	img = cv2.imread(in_path)
	if img is None:
		sys.exit(f"ERROR: could not read {in_path}")

	faces = app.get(img)
	if faces:
		result = img.copy()
		for face in faces:
			result = swapper.get(result, face, source_face, paste_back=True)
		print(f"  {len(faces)} face(s) swapped")
	else:
		print("  WARN: no face detected, image passed through unchanged")
		result = img
	cv2.imwrite(out_path, result)


def process_clip(clip_path, output_path, app, swapper, source_face):
	"""
	Process a single video clip: detect faces in each frame and swap them.
	Frames with no detected face are passed through unchanged.

	@param clip_path path to input clip
	@param output_path path to write swapped clip
	@param app FaceAnalysis instance
	@param swapper inswapper model
	@param source_face master face object with averaged embedding
	"""
	cap = cv2.VideoCapture(clip_path)
	fps = cap.get(cv2.CAP_PROP_FPS)
	w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
	total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

	swapped_count = 0
	frame_idx = 0

	while True:
		ret, frame = cap.read()
		if not ret:
			break

		faces = app.get(frame)
		if faces:
			# Swap all detected faces in the frame
			result = frame.copy()
			for face in faces:
				result = swapper.get(result, face, source_face, paste_back=True)
			swapped_count += 1
		else:
			result = frame

		out.write(result)
		frame_idx += 1

	cap.release()
	out.release()
	return frame_idx, swapped_count


def reencode_clip(raw_path, final_path):
	"""
	Re-encode from opencv's mp4v to proper h264 with ffmpeg.
	Matches original quality settings.
	"""
	cmd = (
		f'ffmpeg -y -i "{raw_path}" '
		f"-c:v libx264 -crf 17 -preset slow -profile:v baseline -pix_fmt yuv420p "
		f'"{final_path}" 2>/dev/null'
	)
	os.system(cmd)
	os.remove(raw_path)


def collect_videos(input_dir):
	"""All videos in a directory, sorted by name; this order is the concat order."""
	videos = []
	for ext in VIDEO_EXTS:
		videos += glob.glob(os.path.join(input_dir, "*" + ext))
	return sorted(videos)


def classify_input(input_path):
	"""'dir', 'video', or 'image' for a candidate path."""
	if os.path.isdir(input_path):
		return "dir"
	if input_path.lower().endswith(VIDEO_EXTS):
		return "video"
	return "image"


def default_output(input_path, kind):
	"""Output path used when --output is not given."""
	if kind == "image":
		stem, ext = os.path.splitext(input_path)
		# ponytail: imwrite cannot write every input format, fall back to png
		if ext.lower() not in WRITABLE_IMG_EXTS:
			ext = ".png"
		return stem + "-swapped" + ext
	if kind == "video":
		return os.path.splitext(input_path)[0] + "-swapped.mp4"
	# Directory: keep the historical name for the default clips dir so the
	# no-argument run still produces yes_post-z.mp4; any other directory gets
	# its own name instead of clobbering the original montage.
	if os.path.abspath(input_path) == os.path.join(PROJ, "clips"):
		return os.path.join(PROJ, "yes_post-z.mp4")
	name = os.path.basename(os.path.normpath(input_path))
	return os.path.join(PROJ, name + "-swapped.mp4")


def main():
	ap = argparse.ArgumentParser(
		description="Swap reference faces onto a candidate video, image, or directory of videos.")
	ap.add_argument("--refs", nargs="+",
		default=[os.path.join(PROJ, p) for p in DEFAULT_REFS],
		help="reference face photos of the face to paste (default: z1.webp z2.jpg z3.avif z4.jpg)")
	ap.add_argument("--input", default=os.path.join(PROJ, "clips"),
		help="candidate: video file, image file, or directory of videos (default: clips/)")
	ap.add_argument("--output",
		help="output path (default: yes_post-z.mp4 for the default clips dir, "
		     "<input>-swapped otherwise)")
	args = ap.parse_args()

	fetch_missing_refs(args.refs)
	missing = [p for p in args.refs if not os.path.exists(p)]
	if missing:
		sys.exit(f"ERROR: missing reference photos: {', '.join(missing)}")

	kind = classify_input(args.input)
	output = args.output or default_output(args.input, kind)

	os.makedirs(OUT_DIR, exist_ok=True)

	print("Loading models...")
	app, swapper = init_models()

	print("Building master face from reference photos...")
	source_face, _ = build_master_embedding(app, args.refs)

	if kind == "image":
		print(f"\nSwapping onto image {args.input}")
		swap_image(args.input, output, app, swapper, source_face)
	elif kind == "video":
		print(f"\nProcessing {args.input}...")
		raw_out = os.path.splitext(output)[0] + "_raw.mp4"
		frames, swapped = process_clip(args.input, raw_out, app, swapper, source_face)
		reencode_clip(raw_out, output)
		print(f"  {frames} frames, {swapped} with face swap")
	else:
		clips = collect_videos(args.input)
		if not clips:
			sys.exit(f"ERROR: no videos found in {args.input}")

		print(f"\nProcessing {len(clips)} clips...")
		for i, clip_path in enumerate(clips):
			name = os.path.basename(clip_path)
			raw_out = os.path.join(OUT_DIR, f"raw_{name}")
			final_out = os.path.join(OUT_DIR, name)

			frames, swapped = process_clip(clip_path, raw_out, app, swapper, source_face)
			reencode_clip(raw_out, final_out)

			print(f"  [{i+1:2d}/{len(clips)}] {name}: {frames} frames, {swapped} with face swap")

		# Concatenate all swapped clips back together
		print("\nConcatenating clips...")
		concat_list = os.path.join(OUT_DIR, "concat.txt")
		with open(concat_list, "w") as f:
			for clip_path in clips:
				name = os.path.basename(clip_path)
				f.write(f"file '{os.path.join(OUT_DIR, name)}'\n")

		cmd = (
			f'ffmpeg -y -f concat -safe 0 -i "{concat_list}" '
			f"-c copy "
			f'"{output}" 2>/dev/null'
		)
		os.system(cmd)
		os.remove(concat_list)

	print(f"\nDone! Output: {output}")


if __name__ == "__main__":
	main()
