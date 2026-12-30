import math
from skimage import io, color
import numpy as np
from tqdm import trange


class Cluster(object):
    cluster_index = 1

    def __init__(self, h, w, l=0, a=0, b=0):
        self.update(h, w, l, a, b)
        self.no = self.cluster_index
        Cluster.cluster_index += 1

    def update(self, h, w, l, a, b):
        self.h = h
        self.w = w
        self.l = l
        self.a = a
        self.b = b

    def __str__(self):
        return "{},{}:{} {} {} ".format(self.h, self.w, self.l, self.a, self.b)

    def __repr__(self):
        return self.__str__()


class SLICProcessor(object):
    @staticmethod
    def open_image(path):
        rgb = io.imread(path)
        lab_arr = color.rgb2lab(rgb)
        return lab_arr

    @staticmethod
    def save_lab_image(path, lab_arr):
        rgb_arr = color.lab2rgb(lab_arr)
        rgb_arr = (rgb_arr * 255).clip(0, 255).astype(np.uint8)
        io.imsave(path, rgb_arr)

    def make_cluster(self, h, w):
        h = int(h)
        w = int(w)
        return Cluster(h, w,
                       self.data[h][w][0],
                       self.data[h][w][1],
                       self.data[h][w][2])

    def __init__(self, filename, K, M):
        self.K = K
        self.M = M

        self.data = self.open_image(filename)
        self.image_height = self.data.shape[0]
        self.image_width = self.data.shape[1]
        self.N = self.image_height * self.image_width
        self.S = int(math.sqrt(self.N / self.K))

        self.clusters = []
        self.label = np.full((self.image_height, self.image_width), -1, dtype=np.int32)
        self.dis = np.full((self.image_height, self.image_width), np.inf)

    def init_clusters(self):
        h = self.S / 2
        w = self.S / 2
        while h < self.image_height:
            while w < self.image_width:
                self.clusters.append(self.make_cluster(h, w))
                w += self.S
            w = self.S / 2
            h += self.S

    def get_gradient(self, h, w):
        if w + 1 >= self.image_width:
            w = self.image_width - 2
        if h + 1 >= self.image_height:
            h = self.image_height - 2

        gradient = self.data[h + 1][w + 1][0] - self.data[h][w][0] + \
                   self.data[h + 1][w + 1][1] - self.data[h][w][1] + \
                   self.data[h + 1][w + 1][2] - self.data[h][w][2]
        return gradient

    def move_clusters(self):
        for cluster in self.clusters:
            cluster_gradient = self.get_gradient(cluster.h, cluster.w)
            for dh in range(-1, 2):
                for dw in range(-1, 2):
                    _h = cluster.h + dh
                    _w = cluster.w + dw
                    new_gradient = self.get_gradient(_h, _w)
                    if new_gradient < cluster_gradient:
                        cluster.update(_h, _w, self.data[_h][_w][0], self.data[_h][_w][1], self.data[_h][_w][2])
                        cluster_gradient = new_gradient

    def assignment(self):
        for idx, cluster in enumerate(self.clusters):
            h_min = max(0, cluster.h - 2 * self.S)
            h_max = min(self.image_height, cluster.h + 2 * self.S)
            w_min = max(0, cluster.w - 2 * self.S)
            w_max = min(self.image_width, cluster.w + 2 * self.S)

            hh, ww = np.meshgrid(
                np.arange(h_min, h_max),
                np.arange(w_min, w_max),
                indexing='ij',
            )

            L = self.data[hh, ww, 0]
            A = self.data[hh, ww, 1]
            B = self.data[hh, ww, 2]

            Dc2 = (L - cluster.l) ** 2 + (A - cluster.a) ** 2 + (B - cluster.b) ** 2
            Ds2 = (hh - cluster.h) ** 2 + (ww - cluster.w) ** 2
            D = np.sqrt(Dc2 / (self.M ** 2) + Ds2 / (self.S ** 2))

            cur_dis = self.dis[hh, ww]
            mask = D < cur_dis
            if not mask.any():
                continue

            self.dis[hh[mask], ww[mask]] = D[mask]
            self.label[hh[mask], ww[mask]] = idx

    def update_cluster(self):
        flat_label = self.label.ravel()
        hs, ws = np.indices((self.image_height, self.image_width))
        hs = hs.ravel()
        ws = ws.ravel()

        valid = flat_label >= 0
        n = len(self.clusters)

        counts = np.bincount(flat_label[valid], minlength=n)
        sum_h = np.bincount(flat_label[valid], weights=hs[valid], minlength=n)
        sum_w = np.bincount(flat_label[valid], weights=ws[valid], minlength=n)

        for idx, cluster in enumerate(self.clusters):
            if counts[idx] == 0:
                continue
            _h = int(sum_h[idx] / counts[idx])
            _w = int(sum_w[idx] / counts[idx])
            cluster.update(_h, _w,
                           self.data[_h][_w][0],
                           self.data[_h][_w][1],
                           self.data[_h][_w][2])

    def save_current_image(self, name):
        image_arr = np.copy(self.data)
        for idx, cluster in enumerate(self.clusters):
            mask = self.label == idx
            image_arr[mask, 0] = cluster.l
            image_arr[mask, 1] = cluster.a
            image_arr[mask, 2] = cluster.b
            image_arr[cluster.h, cluster.w, 0] = 0
            image_arr[cluster.h, cluster.w, 1] = 0
            image_arr[cluster.h, cluster.w, 2] = 0
        self.save_lab_image(name, image_arr)

    def iterate_10times(self):
        self.init_clusters()
        self.move_clusters()
        for i in trange(10):
            self.assignment()
            self.update_cluster()
            name = 'lenna_M{m}_K{k}_loop{loop}.png'.format(loop=i, m=self.M, k=self.K)
            self.save_current_image(name)


if __name__ == '__main__':
    p = SLICProcessor('Lenna.png', 200, 40)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 300, 40)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 500, 40)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 1000, 40)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 200, 5)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 300, 5)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 500, 5)
    p.iterate_10times()
    p = SLICProcessor('Lenna.png', 1000, 5)
    p.iterate_10times()