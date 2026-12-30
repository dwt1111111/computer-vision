from common import *
import json
import time

sections = {}
def task(key, source):
    sections[key] = source.strip() + '\n'
    exec(compile(source, key + '.py', 'exec'), globals())

task('01_filter2d', '''
img = read('rice.png')
kernel = np.ones((5, 5), np.float32) / 25
filtered = cv2.filter2D(img, -1, kernel)
save('01_filter2d', [img, filtered],
     ['原图 rice.png', '5×5 归一化卷积滤波'])
''')

task('02_mean', '''
img = read('rice.png')
blur3 = cv2.blur(img, (3, 3))
blur5 = cv2.blur(img, (5, 5))
box5 = cv2.boxFilter(img, -1, (5, 5), normalize=True)
assert np.array_equal(blur5, box5)
save('02_mean', [img, blur3, blur5, box5],
     ['原图', 'blur 3×3', 'blur 5×5', 'boxFilter 5×5'])
''')

task('03_gaussian', '''
img = read('rice.png')
sigma = 1.1  # 5×5 自动核对应的 sigma
g = cv2.getGaussianKernel(5, sigma)
kernel = g @ g.T  # 两个一维高斯核的外积
manual = cv2.filter2D(img, -1, kernel)
auto = cv2.GaussianBlur(img, (5, 5), 0)
reference = cv2.GaussianBlur(img, (5, 5), sigma)
error = np.abs(manual.astype(int) - reference.astype(int))
assert error.max() <= 1  # 不同运算路径的舍入差异
save('03_gaussian', [img, auto, manual, reference],
     ['原图', 'GaussianBlur 自动 sigma',
      'getGaussianKernel 外积滤波', 'GaussianBlur sigma=1.1'])
''')

task('04_median', '''
img = read('noise.png')  # 附件中的含噪图像
median3 = cv2.medianBlur(img, 3)
median5 = cv2.medianBlur(img, 5)
mean5 = cv2.blur(img, (5, 5))
save('04_median', [img, median3, median5, mean5],
     ['含噪原图 noise.png', '中值滤波 3×3',
      '中值滤波 5×5', '均值滤波 5×5'])
''')

task('05_roberts', '''
gray = read('lena.png', gray=True)
kx = np.array([[-1, 0], [0, 1]], np.float32)
ky = np.array([[0, -1], [1, 0]], np.float32)
gx = cv2.filter2D(gray, cv2.CV_16S, kx)
gy = cv2.filter2D(gray, cv2.CV_16S, ky)
ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
edge = cv2.addWeighted(ax, 0.5, ay, 0.5, 0)
save('05_roberts', [gray, ax, ay, edge],
     ['原图灰度', 'Roberts X', 'Roberts Y', 'Roberts 合成'])
''')

task('06_prewitt', '''
gray = read('lena.png', gray=True)
kx = np.array([[-1, 0, 1]] * 3, np.float32)
ky = kx.T
gx = cv2.filter2D(gray, cv2.CV_16S, kx)
gy = cv2.filter2D(gray, cv2.CV_16S, ky)
ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
edge = cv2.addWeighted(ax, 0.5, ay, 0.5, 0)
save('06_prewitt', [gray, ax, ay, edge],
     ['原图灰度', 'Prewitt X', 'Prewitt Y', 'Prewitt 合成'])
''')

task('07_sobel', '''
gray = read('lena.png', gray=True)
gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
ax, ay = cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy)
edge = cv2.addWeighted(ax, 0.5, ay, 0.5, 0)
save('07_sobel', [gray, ax, ay, edge],
     ['原图灰度', 'Sobel X', 'Sobel Y', 'Sobel 合成'])
''')

task('08_laplacian', '''
gray = read('lena.png', gray=True)
smooth = cv2.GaussianBlur(gray, (3, 3), 0)
lap = cv2.Laplacian(smooth, cv2.CV_32F, ksize=3)
edge = cv2.convertScaleAbs(lap)
# 使用带符号的二阶导数锐化，避免取绝对值丢失符号
sharp = np.clip(smooth.astype(np.float32) - 0.25 * lap,
                0, 255).astype(np.uint8)
save('08_laplacian', [gray, smooth, edge, sharp],
     ['原图灰度', '高斯预平滑', 'Laplacian ksize=3', '锐化结果'])
''')

task('09_comparison', '''
img = read('lena.png')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
smooth = cv2.GaussianBlur(gray, (3, 3), 0)
_, binary = cv2.threshold(smooth, 127, 255, cv2.THRESH_BINARY)
def combine(src, kx, ky):
    x = cv2.filter2D(src, cv2.CV_16S, np.float32(kx))
    y = cv2.filter2D(src, cv2.CV_16S, np.float32(ky))
    return cv2.addWeighted(cv2.convertScaleAbs(x), 0.5,
                           cv2.convertScaleAbs(y), 0.5, 0)
roberts = combine(binary, [[-1, 0], [0, 1]],
                  [[0, -1], [1, 0]])
px = np.array([[-1, 0, 1]] * 3)
prewitt = combine(binary, px, px.T)
sx = cv2.Sobel(binary, cv2.CV_16S, 1, 0, ksize=3)
sy = cv2.Sobel(binary, cv2.CV_16S, 0, 1, ksize=3)
sobel = cv2.addWeighted(cv2.convertScaleAbs(sx), 0.5,
                        cv2.convertScaleAbs(sy), 0.5, 0)
lap = cv2.convertScaleAbs(cv2.Laplacian(
    binary, cv2.CV_16S, ksize=3))
save('09_comparison', [img, binary, roberts, prewitt, sobel, lap],
     ['原图', '高斯平滑后阈值化', 'Roberts', 'Prewitt',
      'Sobel', 'Laplacian'], cols=3)
''')

task('10_pythonsift', '''
# pysift.py 来源 https://github.com/rmislam/PythonSIFT
import pysift
import time
gray = read('lena.png', gray=True)
gray = cv2.resize(gray, (256, 256))
t0 = time.perf_counter()
kp, des = pysift.computeKeypointsAndDescriptors(gray)
elapsed = time.perf_counter() - t0
assert des.shape == (len(kp), 128)
view = cv2.drawKeypoints(gray, kp, None, color=(0, 190, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
base = pysift.generateBaseImage(gray.astype(np.float32), 1.6, 0.5)
kernels = pysift.generateGaussianKernels(1.6, 3)
octaves = pysift.computeNumberOfOctaves(base.shape)
gaussians = pysift.generateGaussianImages(base, octaves, kernels)
dogs = pysift.generateDoGImages(gaussians)
dog = cv2.normalize(dogs[0][1], None, 0, 255,
                    cv2.NORM_MINMAX).astype(np.uint8)
save('10_pythonsift', [gray, view, gaussians[0][2], dog],
     ['输入 Lena 256×256', f'PythonSIFT 关键点 {len(kp)} 个',
      '第 0 组高斯尺度图像', '第 0 组 DoG 图像'])
print('PythonSIFT:', len(kp), des.shape, round(elapsed, 2), 's')
''')
custom_stats = dict(keypoints=len(kp), descriptors=list(des.shape), seconds=elapsed)

task('11_matching', '''
img1, img2 = read('Eiffel_2.jpg'), read('Eiffel_1.jpg')
g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create()
k1, d1 = sift.detectAndCompute(g1, None)
k2, d2 = sift.detectAndCompute(g2, None)
# 原 Notebook 的交叉检验匹配
cross = cv2.BFMatcher(cv2.NORM_L1, crossCheck=True)
matches = sorted(cross.match(d1, d2), key=lambda m: m.distance)
original = cv2.drawMatches(img1, k1, img2, k2, matches[:50],
    None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
# SIFT 描述子使用 L2 距离和 Lowe 比值检验
bf = cv2.BFMatcher(cv2.NORM_L2)
pairs = bf.knnMatch(d1, d2, k=2)
good = [a for pair in pairs if len(pair) == 2
        for a, b in [pair] if a.distance < 0.75 * b.distance]
improved = cv2.drawMatches(img1, k1, img2, k2, good[:50],
    None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
save('11_matching', [original, improved],
     [f'Notebook L1 交叉检验 前50组 共{len(matches)}组',
      f'L2 比值检验0.75 前50组 共{len(good)}组'])
''')
matching_stats = dict(keypoints=[len(k1),len(k2)], cross=len(matches), ratio=len(good))
(OUT / 'task_sources.json').write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding='utf8')
(OUT / 'task_stats.json').write_text(json.dumps(dict(custom=custom_stats, matching=matching_stats), ensure_ascii=False, indent=2), encoding='utf8')
