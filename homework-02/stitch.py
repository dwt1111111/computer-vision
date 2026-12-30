# %% 1 读取图像与提取 SIFT 特征
from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'image'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
cv2.setRNGSeed(42)
def read(name):
    data = np.fromfile(DATA / name, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(name)
    return image
def write(name, image):
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('图像编码失败')
    buf.tofile(OUT / (name + '.png'))

a, b = read('in1.png'), read('in2.png')
sift = cv2.SIFT_create()
ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
if da is None or db is None:
    raise RuntimeError('图像中未提取到足够的特征')

# %% 2 比值检验与 RANSAC 单应矩阵
bf = cv2.BFMatcher(cv2.NORM_L2)
pairs = bf.knnMatch(da, db, k=2)
good = [m for pair in pairs if len(pair) == 2
        for m, n in [pair] if m.distance < 0.75 * n.distance]
if len(good) < 4:
    raise RuntimeError('可靠匹配少于4组')
src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
if H is None or mask is None or mask.sum() < 4:
    raise RuntimeError('单应矩阵估计失败')
inliers = mask.ravel().astype(bool)
projected = cv2.perspectiveTransform(src, H)
errors = np.linalg.norm(projected - dst, axis=2).ravel()
rmse = np.sqrt(np.mean(errors[inliers] ** 2))
vis = cv2.drawMatches(a, ka, b, kb, good, None,
    matchesMask=mask.ravel().tolist(), matchColor=(0, 210, 0),
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
write('stitch_matches', vis)

# %% 3 计算画布并执行透视变换
ha, wa = a.shape[:2]
hb, wb = b.shape[:2]
ca = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]])
cb = np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])
warped_corners = cv2.perspectiveTransform(ca[None], H)[0]
corners = np.vstack([warped_corners, cb])
x0, y0 = np.floor(corners.min(axis=0)).astype(int)
x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
size = (int(x1 - x0), int(y1 - y0))
if min(size) <= 0 or size[0] * size[1] > 40_000_000:
    raise RuntimeError('画布尺寸异常，请检查匹配')
warp_a = cv2.warpPerspective(a, T @ H, size)
warp_b = cv2.warpPerspective(b, T, size)
# 单独变换有效区域掩膜，避免把真实黑色像素误判为背景
ma = cv2.warpPerspective(np.ones((ha, wa), np.uint8),
    T @ H, size, flags=cv2.INTER_NEAREST)
mb = cv2.warpPerspective(np.ones((hb, wb), np.uint8),
    T, size, flags=cv2.INTER_NEAREST)

# %% 4 距离加权融合与裁剪
# 补零边框，使距离变换能正确测量图像边缘距离
def distance(mask):
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1,
        cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]

dist_a, dist_b = distance(ma), distance(mb)
total = dist_a + dist_b
alpha = np.divide(dist_a, total, out=np.zeros_like(total),
                  where=total > 0)[..., None]
fused = warp_a.astype(np.float32) * alpha \
      + warp_b.astype(np.float32) * (1 - alpha)
fused = np.clip(np.rint(fused), 0, 255).astype(np.uint8)
union = (ma | mb).astype(np.uint8)
x, y, w, h = cv2.boundingRect(union)
panorama = fused[y:y+h, x:x+w]
write('stitch_final', panorama)
stats = dict(keypoints=[len(ka), len(kb)], matches=len(good),
    inliers=int(inliers.sum()), inlier_ratio=float(inliers.mean()),
    rmse=float(rmse), size=[w, h], H=H.tolist(),
    opencv=cv2.__version__, numpy=np.__version__)
(OUT / 'stitch_stats.json').write_text(
    json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf8')
print(json.dumps(stats, ensure_ascii=False, indent=2))
