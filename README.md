# MixFormerV2 RKNN Runtime C++ Tracker

A C++17 single-object tracking application that runs **MixFormerV2** on Rockchip NPUs through the **RKNN Runtime C API**. OpenCV provides video/camera input, ROI selection, visualization, optional recording, and performance measurement.

The project targets RK3588-class boards such as the **Orange Pi 5 Plus**.

## Features

- MixFormerV2 inference with RKNN Runtime
- RK3588 NPU execution using `RKNN_NPU_CORE_0_1_2`
- Video-file and V4L2 camera input
- Interactive ROI initialization and reinitialization
- Bounding-box and confidence visualization
- Optional output-video recording
- Tracker and capture-plus-tracking FPS
- NPU graph timing through `RKNN_QUERY_PERF_RUN`
- RKNN backend latency measurement
- Semantic tensor lookup by name
- Cached initial and online template tensors
- Reused search-tensor allocation
- Periodic online-template update

## Processing Pipeline

```text
Video file or V4L2 camera
            |
            v
      OpenCV capture
            |
            v
    Interactive ROI selection
            |
            v
Initial and online template extraction
            |
            v
RGB conversion + ImageNet normalization
            |
            v
      NHWC FP32 input tensors
            |
            v
      RKNN Runtime inference
            |
            v
Bounding-box mapping and clipping
            |
            v
Visualization, recording, and benchmarks
```

## Expected RKNN Model Interface

The application resolves tensors by semantic names rather than depending on conversion order.

### Inputs

| Tensor | Expected shape | Host format |
|---|---:|---|
| `img_t` | `1 x 112 x 112 x 3` | NHWC FP32 |
| `img_ot` | `1 x 112 x 112 x 3` | NHWC FP32 |
| `img_search` | `1 x 224 x 224 x 3` | NHWC FP32 |

### Outputs

| Tensor | Description |
|---|---|
| `pred_boxes` | Normalized `center_x, center_y, width, height` box |
| `pred_scores` | Tracking confidence score |

The runtime expects exactly three inputs and two outputs.

## Project Structure

```text
MixFormerV2_rknn/
├── CMakeLists.txt
├── README.md
├── GITHUB_PUBLISH.md
├── include/
│   ├── mixformer.h
│   └── mixformer_main.h
├── src/
│   ├── main.cpp
│   ├── mixformer.cpp
│   └── mixformer_main.cpp
├── model/
├── third_party/
│   └── rknn/
│       ├── include/
│       └── lib/
├── build/
└── out/
```

The current `CMakeLists.txt` builds only:

```text
src/main.cpp
src/mixformer.cpp
```

`src/mixformer_main.cpp` and `include/mixformer_main.h` are not part of the current executable target.

## Requirements

- Linux on a supported Rockchip device
- CMake 3.16 or newer
- C++17 compiler
- OpenCV development package
- RKNN Runtime header and shared library:
  - `rknn_api.h`
  - `librknnrt.so`
- Compatible MixFormerV2 `.rknn` model
- Graphical desktop session for ROI selection and display

## Install Dependencies

```bash
sudo apt update

sudo apt install -y \
    build-essential \
    cmake \
    git \
    libopencv-dev \
    v4l-utils
```

## RKNN Runtime Setup

The project searches for RKNN Runtime in this order:

1. CMake variable `RKNN_RUNTIME_ROOT`
2. Environment variable `RKNN_RUNTIME_ROOT`
3. `third_party/rknn`
4. Selected system paths

Expected local layout:

```text
third_party/rknn/
├── include/
│   └── rknn_api.h
└── lib/
    └── librknnrt.so
```

A custom location can be supplied with:

```bash
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DRKNN_RUNTIME_ROOT=/absolute/path/to/rknn/runtime
```

The recommended Git history does not include downloaded RKNN Runtime binaries. Obtain the runtime package appropriate for the target board.

## Model Setup

Place the RKNN model at:

```text
model/mixformer_v2_fp16.rknn
```

Example:

```bash
mkdir -p model
cp /path/to/mixformer_v2_fp16.rknn model/mixformer_v2_fp16.rknn
```

Model files are excluded from Git by the recommended `.gitignore`.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

Executable:

```text
build/main
```

## Usage

Show help:

```bash
./build/main --help
```

### Video File

```bash
./build/main \
    ./model/mixformer_v2_fp16.rknn \
    ./plane.mp4 \
    ./out/track_result_rknn.mp4
```

When the output path is omitted in video mode, the default is:

```text
./out/track_result_rknn.mp4
```

### V4L2 Camera

Without recording:

```bash
./build/main \
    ./model/mixformer_v2_fp16.rknn \
    /dev/video0 \
    640 \
    480 \
    30
```

With recording:

```bash
./build/main \
    ./model/mixformer_v2_fp16.rknn \
    /dev/video0 \
    640 \
    480 \
    30 \
    ./out/camera_tracking.mp4
```

## Controls

| Key | Action |
|---|---|
| `R` | Select a new ROI and reinitialize tracking |
| `Space` or `P` | Pause or resume |
| `Q` or `Esc` | Quit |
| `Enter` or `Space` in ROI window | Confirm ROI |
| `C` in ROI window | Cancel ROI selection |

## Performance Measurements

### TRACK FPS

Measures the complete `tracker.track()` call, including search-crop extraction, preprocessing, RKNN inference, output retrieval, and postprocessing.

### CAP+TRACK FPS

Measures frame capture plus the complete tracking operation.

### NPU Timing

The runtime queries:

```cpp
RKNN_QUERY_PERF_RUN
```

### RKNN Backend Timing

Measures:

- `rknn_inputs_set`
- `rknn_run`
- `rknn_outputs_get`
- output copies
- `rknn_outputs_release`

The first 20 processed frames are excluded from accumulated benchmark averages.

## Tensor Preprocessing

Images are converted from BGR to RGB, scaled to `[0, 1]`, normalized with ImageNet statistics, and stored as interleaved NHWC FP32 data.

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

## Template Caching

- Initial template preprocessing occurs once during `init_track()`.
- The online template initially copies the normalized initial template.
- Online-template preprocessing runs only at the configured update interval.
- The search input reuses one host allocation across frames.

## Tracker Configuration

Defaults in `include/mixformer.h`:

```cpp
struct Config {
    float template_factor = 2.0f;
    float search_factor = 4.5f;
    int template_size = 112;
    int search_size = 224;
    int update_interval = 200;
};
```

Changing the template or search size requires an RKNN model with matching input dimensions.

## Camera Notes

The camera path uses V4L2, requests YUYV, requests a one-frame buffer, and performs a 20-frame warm-up.

Inspect devices and supported modes:

```bash
v4l2-ctl --list-devices
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

## Troubleshooting

### RKNN Runtime not found

Configure explicitly:

```bash
cmake -S . -B build \
    -DRKNN_RUNTIME_ROOT=/absolute/path/to/rknn/runtime
```

### Shared library cannot be loaded

```bash
ldd build/main
export LD_LIBRARY_PATH="$PWD/third_party/rknn/lib:$LD_LIBRARY_PATH"
```

### RKNN model initialization fails

Check that the model targets the correct Rockchip platform and that RKNN Runtime and driver versions are compatible.

### Tensor-name validation fails

The model must expose:

```text
img_t
img_ot
img_search
pred_boxes
pred_scores
```

### Camera cannot be opened

```bash
ls -l /dev/video*
v4l2-ctl --device=/dev/video0 --all
fuser /dev/video0
```

## Recommended GitHub Repository

Name:

```text
MixFormerV2-RKNNRuntime-CPP
```

Description:

> C++17 MixFormerV2 single-object tracker accelerated with Rockchip RKNN Runtime, supporting RK3588 NPU inference, video/webcam input, ROI selection, visualization, recording, and performance benchmarking.

Suggested topics:

```text
mixformer
mixformerv2
single-object-tracking
object-tracking
rknn
rknn-runtime
rk3588
rockchip
orangepi
npu
opencv
cpp
computer-vision
edge-ai
```

## Files Not Included in Git

The recommended repository does not commit:

```text
build/
out/*.mp4
plane.mp4
third_party/
model/*.rknn
model/*.onnx
```

## Attribution and Licensing

This repository contains a custom C++ RKNN Runtime integration around MixFormerV2.

Before public distribution:

1. Credit the original MixFormerV2 paper and implementation used to create the model.
2. Verify the upstream source-code license.
3. Verify whether ONNX and RKNN model files may be redistributed.
4. Verify the redistribution terms for `rknn_api.h` and `librknnrt.so`.
5. Add a `LICENSE` file only for code you are authorized to license.
6. Preserve required Rockchip and third-party notices.

No project license is declared by this README.
