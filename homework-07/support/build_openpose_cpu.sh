#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$ROOT/02_openpose/support/openpose"
for command in cmake g++ make protoc; do
  command -v "$command" >/dev/null || { echo "缺少 $command，请先按 02_openpose/README.md 安装编译依赖。"; exit 1; }
done
ARGS=()
# 某些平台保留了库和头文件，但缺少 OpenCV 元包中的 CMake 配置。
if [ ! -f /usr/lib/x86_64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake ] && [ ! -f /usr/local/lib/cmake/opencv4/OpenCVConfig.cmake ]; then
  if [ -f /usr/include/opencv4/opencv2/core.hpp ]; then
    mkdir -p "$ROOT/02_openpose/support/opencv-config"
    cat > "$ROOT/02_openpose/support/opencv-config/OpenCVConfig.cmake" <<'EOF'
set(OpenCV_FOUND TRUE)
set(OpenCV_VERSION "4.5.4")
set(OpenCV_VERSION_MAJOR 4)
set(OpenCV_INCLUDE_DIRS /usr/include/opencv4)
set(OpenCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_videoio opencv_video opencv_calib3d opencv_objdetect)
EOF
    ARGS+=("-DOpenCV_DIR=$ROOT/02_openpose/support/opencv-config")
  fi
fi
cmake -S "$SOURCE" -B "$SOURCE/build" -DCMAKE_BUILD_TYPE=Release -DGPU_MODE=CPU_ONLY -DUSE_MKL=OFF -DUSE_CUDNN=OFF -DBUILD_PYTHON=OFF -DBUILD_EXAMPLES=ON -DDOWNLOAD_BODY_25_MODEL=OFF -DDOWNLOAD_BODY_COCO_MODEL=OFF -DDOWNLOAD_BODY_MPI_MODEL=OFF -DDOWNLOAD_FACE_MODEL=OFF -DDOWNLOAD_HAND_MODEL=OFF "${ARGS[@]}"
cmake --build "$SOURCE/build" --parallel 4
echo 'OpenPose CPU 编译完成。可以进入 02_openpose 运行 support/run.py。'
