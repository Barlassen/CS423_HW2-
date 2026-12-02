# builds the figures for the report from the files in HW2_S033303/output (not part of the submission code)
import sys, cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "../HW2_S033303")
import os
os.chdir("../HW2_S033303")
import HW2_S033303 as h
F = "../report/fig/"

def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def grid(paths, titles, ncols, out, w=12, rot=False):
    n = len(paths); nrows = (n + ncols - 1) // ncols
    imgs = [cv2.imread(p) for p in paths]
    if rot:
        imgs = [cv2.rotate(i, cv2.ROTATE_90_COUNTERCLOCKWISE) if i.shape[0] > i.shape[1] else i for i in imgs]
    ar = imgs[0].shape[0] / imgs[0].shape[1]
    fig, axs = plt.subplots(nrows, ncols, figsize=(w, w / ncols * ar * nrows + 0.4 * nrows))
    for ax, im, t in zip(np.ravel(axs), imgs, titles):
        ax.imshow(rgb(im) if im.ndim == 3 else im, cmap="gray"); ax.set_title(t, fontsize=10); ax.axis("off")
    for ax in np.ravel(axs)[n:]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(F + out, dpi=110); plt.close()

# 1) pipeline on coins.jpg with the 2D accumulator for r = 46
p = h.params["coins.jpg"]; img = h.load("coins.jpg")
circles, acc, radii, edges = h.detect(img, p)
i = list(radii).index(46)
fig, axs = plt.subplots(2, 2, figsize=(12, 6.6))
axs[0, 0].imshow(rgb(img)); axs[0, 0].set_title("(a) input")
axs[0, 1].imshow(edges, cmap="gray"); axs[0, 1].set_title("(b) Canny edges")
im = axs[1, 0].imshow(acc[i], cmap="hot"); axs[1, 0].set_title("(c) accumulator slice for r = 46")
plt.colorbar(im, ax=axs[1, 0], fraction=0.03)
axs[1, 1].imshow(rgb(h.draw_circles(img, circles))); axs[1, 1].set_title("(d) detected circles")
for a in axs.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(F + "fig1_pipeline.png", dpi=110); plt.close()

# 2) accumulator slices of shapes (r = 50 and r = 26, the ring)
p = h.params["shapes_synthetic.png"]; img = h.load("shapes_synthetic.png")
gray, edges = h.get_edges(img, *p["canny"])
acc, radii = h.hough_circles_acc(edges, p["r_min"], p["r_max"])
fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
axs[0].imshow(rgb(img)); axs[0].set_title("shapes_synthetic.png")
for ax, r in zip(axs[1:], [50, 26]):
    im = ax.imshow(acc[list(radii).index(r)], cmap="hot", vmax=3.7); ax.set_title(f"accumulator slice, r = {r}")
    plt.colorbar(im, ax=ax, fraction=0.035)
for a in axs: a.axis("off")
plt.tight_layout(); plt.savefig(F + "fig2_acc_shapes.png", dpi=110); plt.close()

# 3) results on the provided images, mine vs OpenCV
names = ["coins", "shapes_synthetic", "billiard_balls"]
paths, titles = [], []
for n in names:
    paths += [f"output/{n}_mine.png", f"output/{n}_opencv.png"]; titles += [f"{n}: my detector", f"{n}: OpenCV HoughCircles"]
grid(paths, titles, 2, "fig3_results_a.png")
paths, titles = [], []
for n in ["coins_cluttered", "dartboard"]:
    paths += [f"output/{n}_mine.png", f"output/{n}_opencv.png"]; titles += [f"{n}: my detector", f"{n}: OpenCV HoughCircles"]
grid(paths, titles, 2, "fig4_results_b.png")

# 4) support check on a synthetic image (squares vs circles)
syn = np.full((260, 620, 3), 235, np.uint8)
for k, r in enumerate([20, 30, 40]):
    cx = 90 + k * 210
    cv2.rectangle(syn, (cx - r, 70 - r), (cx + r, 70 + r), (90, 120, 200), -1)
    cv2.circle(syn, (cx, 190), r, (90, 120, 200), -1)
ps = dict(canny=(50, 150), r_min=15, r_max=45, t=1.2, t_grad=0.3, min_dist=20, r_tol=10, s=20)
gray, edges = h.get_edges(syn, 50, 150)
acc, radii = h.hough_circles_acc(edges, 15, 45)
raw = h.hough_circles_peaks(acc, radii, 1.2, 20, 10, 20)
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
sup = [h.circle_support(edges, gx, gy, x, y, r) for x, y, r, v in raw]
a = h.draw_circles(syn, raw)
b = h.draw_circles(syn, [c for c, s in zip(raw, sup) if s >= 0.6])
for (x, y, r, v), s in zip(raw, sup):
    cv2.putText(a, f"{s:.2f}", (int(x) - 18, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
fig, axs = plt.subplots(1, 2, figsize=(14, 3.2))
axs[0].imshow(rgb(a)); axs[0].set_title("peaks after NMS (number = support)")
axs[1].imshow(rgb(b)); axs[1].set_title("after the support check (support >= 0.6)")
for ax in axs: ax.axis("off")
plt.tight_layout(); plt.savefig(F + "fig5_support.png", dpi=110); plt.close()
print("support values:", [(int(x), int(y), int(r), round(s, 2)) for (x, y, r, v), s in zip(raw, sup)])

# 5) own photo: standard / gradient / OpenCV
grid(["output/my_coins_2_mine.png", "output/my_coins_2_gradient.png", "output/my_coins_2_opencv.png",
      "output/my_coins_1_mine.png", "output/my_coins_1_gradient.png", "output/my_coins_1_opencv.png"],
     ["my_coins_2: standard", "my_coins_2: gradient-guided", "my_coins_2: OpenCV",
      "my_coins_1: standard", "my_coins_1: gradient-guided", "my_coins_1: OpenCV"], 3, "fig6_own.png", w=15, rot=True)

# 6) gradient vs standard on the provided images
grid([f"output/{n}_gradient.png" for n in ["coins_cluttered", "billiard_balls", "dartboard", "shapes_synthetic"]],
     ["coins_cluttered: gradient-guided", "billiard_balls: gradient-guided", "dartboard: gradient-guided", "shapes_synthetic: gradient-guided"],
     2, "fig8_gradient.png")

# 7) video frames
frames, titles = [], []
for v in ["coins_video_1", "coins_video_2"]:
    for m in ["gradient", "standard"]:
        c = cv2.VideoCapture(f"output/{v}_{m}.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, 300); ok, fr = c.read()
        p_ = F + f"_frame_{v}_{m}.png"; cv2.imwrite(p_, fr); frames.append(p_); titles.append(f"{v}, {m} (frame 300)")
grid(frames, titles, 4, "fig9_video.png", w=14)

# the report uses JPEG copies (much smaller PDF)
import glob
for f in glob.glob(F + "fig*.png"):
    cv2.imwrite(f[:-4] + ".jpg", cv2.imread(f), [cv2.IMWRITE_JPEG_QUALITY, 85])
for n in ["dartboard_nms_demo", "shapes_synthetic_nms_demo", "coins_values"]:
    cv2.imwrite(F + n + ".jpg", cv2.imread("output/" + n + ".png"), [cv2.IMWRITE_JPEG_QUALITY, 90])
