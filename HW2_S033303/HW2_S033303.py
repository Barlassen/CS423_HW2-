# CS423 HW2 - Hough Transform (circles)
# Problem 1 and Problem 3. Problem 2 (video) is in HW2_S033303_video.py
import math
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt


def get_edges(img, canny_low=50, canny_high=150):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    edges = cv2.Canny(gray, canny_low, canny_high)
    return gray, edges


def hough_circles_acc(edges, r_min, r_max, r_step=1):
    # acc[i, y, x] = votes for a circle with center (x, y) and radius radii[i]
    H, W = edges.shape
    ys, xs = np.nonzero(edges)
    radii = np.arange(r_min, r_max + 1, r_step)
    acc = np.zeros((len(radii), H, W), np.float32)

    for i, r in enumerate(radii):
        # about one angle per pixel of the circle, so a pixel does not vote twice for the same cell
        n = int(2 * np.pi * r)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        # every edge pixel votes for all centers at distance r from itself
        cx = np.round(xs[:, None] - r * np.cos(t)).astype(int).ravel()
        cy = np.round(ys[:, None] - r * np.sin(t)).astype(int).ravel()
        ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        votes = np.bincount(cy[ok] * W + cx[ok], minlength=H * W)
        # rounding spreads the votes of one center over its 3x3 neighbours, so sum them back
        votes = cv2.boxFilter(votes.reshape(H, W).astype(np.float32), -1, (3, 3), normalize=False)
        # divide by circumference so big circles do not win only because they have more pixels
        # (a full clean circle gives about 3.5, a half circle about 1.8)
        acc[i] = votes / (2 * np.pi * r)
    return acc, radii


def hough_circles_peaks(acc, radii, t, min_dist, r_tol, s):
    # 1) candidates: local maxima of each radius slice that are >= t
    local_max = np.zeros(acc.shape, bool)
    for i in range(len(radii)):
        local_max[i] = (acc[i] == cv2.dilate(acc[i], np.ones((5, 5), np.uint8))) & (acc[i] >= t)
    ri, ys, xs = np.nonzero(local_max)
    vals = acc[ri, ys, xs]
    order = np.argsort(-vals)  # strongest first
    cands = [(vals[k], int(xs[k]), int(ys[k]), int(radii[ri[k]])) for k in order]

    # 2) NMS in (x, y, r): drop a peak if a stronger kept peak has a close center AND a close radius
    circles = []
    for v, x, y, r in cands:
        duplicate = False
        for x2, y2, r2, v2 in circles:
            if math.hypot(x - x2, y - y2) < min_dist and abs(r - r2) < r_tol:
                duplicate = True
                break
        if not duplicate:
            circles.append((x, y, r, v))
        if len(circles) == s:
            break
    return circles  # list of (x, y, r, score)


def draw_circles(img, circles, color=(0, 255, 0)):
    out = img.copy()
    for x, y, r, v in circles:
        cv2.circle(out, (int(x), int(y)), int(r), color, 2)
        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), 3)
    return out


def hough_circles_acc_gradient(gray, edges, r_min, r_max, r_step=1):
    # Problem 3: each edge pixel votes only along its gradient direction (2 cells per radius)
    H, W = edges.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ys, xs = np.nonzero(edges)
    theta = np.arctan2(gy[ys, xs], gx[ys, xs])
    radii = np.arange(r_min, r_max + 1, r_step)
    acc = np.zeros((len(radii), H, W), np.float32)

    for i, r in enumerate(radii):
        # center is r pixels away along the gradient, + or - (object can be brighter or darker)
        for sign in (1, -1):
            cx = np.round(xs - sign * r * np.cos(theta)).astype(int)
            cy = np.round(ys - sign * r * np.sin(theta)).astype(int)
            ok = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
            acc[i] += np.bincount(cy[ok] * W + cx[ok], minlength=H * W).reshape(H, W)
        # the gradient angle has a small error, so the votes spread more: sum over 5x5
        acc[i] = cv2.boxFilter(acc[i], -1, (5, 5), normalize=False) / (2 * np.pi * r)
    return acc, radii


def circle_support(edges, gx, gy, x, y, r):
    # check the circle on the image: walk around it (72 points, every 5 degrees) and count
    # the points that have an edge pixel at most 2 px away whose gradient points to the center.
    # a real circle gives about 0.9, a square only about 0.4 (its sides are straight,
    # so they are far from the circle and their gradient is not toward the center)
    H, W = edges.shape
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    hit = np.zeros(len(t), bool)
    for d in (-2, -1, 0, 1, 2):
        px = np.clip(np.round(x + (r + d) * np.cos(t)).astype(int), 0, W - 1)
        py = np.clip(np.round(y + (r + d) * np.sin(t)).astype(int), 0, H - 1)
        g = np.hypot(gx[py, px], gy[py, px]) + 1e-6
        to_center = np.abs(gx[py, px] * np.cos(t) + gy[py, px] * np.sin(t)) / g  # 1 = points to center
        hit |= (edges[py, px] > 0) & (to_center > 0.95)
    return hit.mean()


def detect(img, p, method="standard"):
    gray, edges = get_edges(img, p["canny"][0], p["canny"][1])
    if method == "standard":
        acc, radii = hough_circles_acc(edges, p["r_min"], p["r_max"], p.get("r_step", 1))
    else:
        acc, radii = hough_circles_acc_gradient(gray, edges, p["r_min"], p["r_max"], p.get("r_step", 1))
    t = p["t"] if method == "standard" else p["t_grad"]
    # take more peaks than needed, keep only the ones that pass the support check, then the best s
    circles = hough_circles_peaks(acc, radii, t, p["min_dist"], p["r_tol"], 100)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    circles = [c for c in circles if circle_support(edges, gx, gy, c[0], c[1], c[2]) >= p.get("min_support", 0.6)]
    return circles[:p["s"]], acc, radii, edges


def opencv_circles(img, p):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=p["min_dist"],
                         param1=p["canny"][1], param2=p["cv_param2"],
                         minRadius=p["r_min"], maxRadius=p["r_max"])
    if c is None:
        return []
    return [(x, y, r, 0) for x, y, r in c[0][:p["s"]]]


# parameters for each image (chosen by trying, explained in the report)
params = {
    # t / t_grad: vote threshold (low, so no circle is missed), min_support: check on the image (removes false ones)
    "coins.jpg":            dict(canny=(50, 150), r_min=35, r_max=60, t=2.4, t_grad=0.3, min_dist=30, r_tol=10, s=8, min_support=0.6, cv_param2=30),
    "shapes_synthetic.png": dict(canny=(50, 150), r_min=20, r_max=70, t=1.5, t_grad=0.3, min_dist=20, r_tol=8, s=10, min_support=0.6, cv_param2=30),
    "billiard_balls.png":   dict(canny=(20, 60), r_min=35, r_max=50, t=1.2, t_grad=0.3, min_dist=40, r_tol=10, s=8, min_support=0.55, cv_param2=20),
    "coins_cluttered.jpg":  dict(canny=(30, 90), r_min=36, r_max=60, t=2.2, t_grad=0.18, min_dist=25, r_tol=20, s=10, min_support=0.5, cv_param2=30),
    "dartboard.png":        dict(canny=(50, 150), r_min=20, r_max=250, r_step=2, t=2.5, t_grad=0.3, min_dist=10, r_tol=7, s=10, min_support=0.6, cv_param2=40),
    # my own photos (Turkish 1 TL coins), resized to 40% because they are 2000 px
    "my_coins_1.jpg":       dict(scale=0.4, canny=(20, 60), r_min=19, r_max=45, t=2.5, t_grad=0.4, min_dist=20, r_tol=20, s=20, min_support=0.65, cv_param2=30),
    "my_coins_2.jpg":       dict(scale=0.4, canny=(20, 60), r_min=19, r_max=45, t=2.5, t_grad=0.4, min_dist=20, r_tol=20, s=20, min_support=0.65, cv_param2=30),
}


def load(name):
    img = cv2.imread("input/" + name)
    if "scale" in params[name]:
        img = cv2.resize(img, None, fx=params[name]["scale"], fy=params[name]["scale"])
    return img


def problem1():
    print("Problem 1")
    for name, p in params.items():
        img = load(name)
        base = name.split(".")[0]

        start = time.time()
        circles, acc, radii, edges = detect(img, p)
        t_mine = (time.time() - start) * 1000

        start = time.time()
        cv_c = opencv_circles(img, p)
        t_cv = (time.time() - start) * 1000

        print(f"{name}: mine {len(circles)} circles {t_mine:.0f} ms | opencv {len(cv_c)} circles {t_cv:.1f} ms")
        for x, y, r, v in circles:
            print(f"   x={x} y={y} r={r} score={v:.2f}")

        cv2.imwrite(f"output/{base}_edges.png", edges)
        cv2.imwrite(f"output/{base}_mine.png", draw_circles(img, circles))
        cv2.imwrite(f"output/{base}_opencv.png", draw_circles(img, cv_c, (255, 0, 255)))

        # 2D accumulator for the radius of the strongest circle
        if circles:
            r = circles[0][2]
            i = list(radii).index(r)
            plt.figure(figsize=(6, 4.5))
            plt.imshow(acc[i], cmap="hot")
            plt.colorbar(label="votes / (2*pi*r)")
            plt.title(f"{name}  accumulator for r = {r}")
            plt.axis("off")
            plt.savefig(f"output/{base}_acc_r{r}.png", bbox_inches="tight", dpi=100)
            plt.close()


def coin_values():
    print("Problem 3 - coin values")
    img = cv2.imread("input/coins.jpg")
    circles, acc, radii, edges = detect(img, params["coins.jpg"])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = img.copy()
    total = 0
    for x, y, r, v in circles:
        # mean saturation inside the coin: the penny is copper (colored), others are silver (gray)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.circle(mask, (int(x), int(y)), int(r * 0.8), 255, -1)
        sat = cv2.mean(hsv[:, :, 1], mask)[0]
        if sat > 60:
            name, cents = "penny", 1
        elif r < 46:
            name, cents = "dime", 10
        elif r < 53:
            name, cents = "nickel", 5
        else:
            name, cents = "quarter", 25
        total += cents
        print(f"   x={x} y={y} r={r} sat={sat:.0f} -> {name}")
        cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 2)
        cv2.putText(out, f"{name} {cents}c", (int(x - r), int(y + r + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(out, f"Total: ${total / 100:.2f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite("output/coins_values.png", out)
    print(f"   total = ${total / 100:.2f}")


def compare_gradient():
    print("Problem 3 - standard vs gradient-guided")
    for name, p in params.items():
        img = load(name)
        base = name.split(".")[0]
        for method in ["standard", "gradient"]:
            start = time.time()
            circles, acc, radii, edges = detect(img, p, method)
            ms = (time.time() - start) * 1000
            print(f"{name:22s} {method:9s} {ms:8.0f} ms  {len(circles)} circles")
        cv2.imwrite(f"output/{base}_gradient.png", draw_circles(img, circles, (255, 128, 0)))


def nms_demo():
    # same accumulator, three different NMS settings
    print("NMS demo")
    for name in ["dartboard.png", "shapes_synthetic.png"]:
        p = params[name]
        img = cv2.imread("input/" + name)
        gray, edges = get_edges(img, p["canny"][0], p["canny"][1])
        acc, radii = hough_circles_acc(edges, p["r_min"], p["r_max"], p.get("r_step", 1))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        settings = [("no NMS", 0, 0), ("center only (r_tol = inf)", p["min_dist"], 1000),
                    (f"min_dist={p['min_dist']}, r_tol={p['r_tol']}", p["min_dist"], p["r_tol"])]
        plt.figure(figsize=(15, 5))
        for k, (title, md, rt) in enumerate(settings):
            circles = hough_circles_peaks(acc, radii, p["t"], md, rt, 100)
            circles = [c for c in circles if circle_support(edges, gx, gy, c[0], c[1], c[2]) >= p["min_support"]][:30]
            print(f"   {name} {title}: {len(circles)} circles")
            plt.subplot(1, 3, k + 1)
            plt.imshow(cv2.cvtColor(draw_circles(img, circles), cv2.COLOR_BGR2RGB))
            plt.title(f"{title}: {len(circles)} circles")
            plt.axis("off")
        plt.savefig(f"output/{name.split('.')[0]}_nms_demo.png", bbox_inches="tight", dpi=80)
        plt.close()


if __name__ == "__main__":
    problem1()
    nms_demo()
    coin_values()
    compare_gradient()
