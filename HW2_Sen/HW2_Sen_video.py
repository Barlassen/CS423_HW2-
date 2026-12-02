# CS423 HW2 - Problem 2: circles in live video (webcam) or in a video file
# webcam:      python HW2_Sen_video.py
# video file:  python HW2_Sen_video.py input/coins_video.mp4
# add "standard" at the end to use the slow 360 degree voting, default is gradient
import sys
import time
import cv2
from HW2_Sen import get_edges, hough_circles_acc, hough_circles_acc_gradient, hough_circles_peaks, draw_circles

source = sys.argv[1] if len(sys.argv) > 1 else 0   # 0 = webcam
method = sys.argv[2] if len(sys.argv) > 2 else "gradient"

width = 360               # every frame is resized to 360 px wide before Hough (fewer pixels = faster)
r_min, r_max = 12, 35     # radius range in the small frame
t = 0.75 if method == "gradient" else 3.1
max_seconds = 10          # only the first 10 s of a video file

cap = cv2.VideoCapture(source)
writer = None
if source != 0:
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    name = source.replace("\\", "/").split("/")[-1].split(".")[0]
    # output is saved at half size to keep the file small
    writer = cv2.VideoWriter(f"output/{name}_{method}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w // 2, h // 2))

times = []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    start = time.time()

    scale = width / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    gray, edges = get_edges(small, 20, 60)
    if method == "gradient":
        acc, radii = hough_circles_acc_gradient(gray, edges, r_min, r_max)
    else:
        acc, radii = hough_circles_acc(edges, r_min, r_max)
    circles = hough_circles_peaks(acc, radii, t, min_dist=15, r_tol=20, s=20)
    # back to full size coordinates
    circles = [(x / scale, y / scale, r / scale, v) for x, y, r, v in circles]

    ms = (time.time() - start) * 1000
    times.append(ms)
    fps = 1000 / ms
    out = draw_circles(frame, circles)
    cv2.putText(out, f"{method}  FPS: {fps:.1f}  circles: {len(circles)}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    if writer:
        writer.write(cv2.resize(out, (w // 2, h // 2)))
        if len(times) >= max_seconds * fps_in:
            break
    cv2.imshow("Hough circles (q to quit)", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()
if times:
    mean_ms = sum(times) / len(times)
    print(f"{method}: {len(times)} frames, {mean_ms:.0f} ms/frame, FPS = {1000 / mean_ms:.1f}")
