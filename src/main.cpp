#include "mixformer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace fs = std::filesystem;

namespace {

constexpr const char* WINDOW_NAME = "MixFormer RKNN Tracking";

cv::Rect select_roi(const cv::Mat& frame) {
    const std::string roi_window =
        "Select ROI - ENTER/SPACE to confirm, C to cancel";

    const cv::Rect roi = cv::selectROI(
        roi_window,
        frame,
        false,
        false);

    cv::destroyWindow(roi_window);
    return roi;
}

DrOBB make_initial_box(const cv::Rect& roi) {
    DrOBB box{};

    box.box.x0 = static_cast<float>(roi.x);
    box.box.y0 = static_cast<float>(roi.y);
    box.box.x1 = static_cast<float>(roi.x + roi.width);
    box.box.y1 = static_cast<float>(roi.y + roi.height);
    box.score = 1.0f;
    box.class_id = 0;

    return box;
}

bool is_camera_source(const std::string& source) {
    return source.rfind("/dev/video", 0) == 0;
}

bool parse_positive_int(
    const char* text,
    const char* argument_name,
    int& value) {

    try {
        std::size_t parsed_chars = 0;
        const int parsed = std::stoi(text, &parsed_chars);

        if (text[parsed_chars] != '\0' || parsed <= 0) {
            throw std::invalid_argument("not a positive integer");
        }

        value = parsed;
        return true;

    } catch (const std::exception&) {
        std::cerr
            << "[ERROR] Invalid "
            << argument_name
            << ": '"
            << text
            << "'. Expected a positive integer.\n";

        return false;
    }
}

void print_usage(const char* program) {
    std::cout
        << "Usage:\n\n"
        << "  Video file:\n"
        << "    "
        << program
        << " MODEL.rknn INPUT.mp4 [OUTPUT.mp4]\n\n"
        << "  V4L2 camera:\n"
        << "    "
        << program
        << " MODEL.rknn /dev/video0 [WIDTH HEIGHT FPS [OUTPUT.mp4]]\n\n"
        << "Examples:\n"
        << "  "
        << program
        << " ./model/mixformer_v2_fp16.rknn"
        << " ./plane.mp4"
        << " ./out/track_result_rknn.mp4\n\n"
        << "  "
        << program
        << " ./model/mixformer_v2_fp16.rknn"
        << " /dev/video0 640 480 30\n";
}

bool open_writer(
    cv::VideoWriter& writer,
    const std::string& output_path,
    double fps,
    const cv::Size& frame_size) {

    if (output_path.empty()) {
        return true;
    }

    const fs::path output_fs_path(output_path);

    if (output_fs_path.has_parent_path()) {
        std::error_code error;
        fs::create_directories(
            output_fs_path.parent_path(),
            error);

        if (error) {
            std::cerr
                << "[ERROR] Cannot create output directory: "
                << output_fs_path.parent_path()
                << " ("
                << error.message()
                << ")\n";

            return false;
        }
    }

    if (fps <= 0.0 || !std::isfinite(fps)) {
        fps = 30.0;
    }

    writer.open(
        output_path,
        cv::VideoWriter::fourcc(
            'm',
            'p',
            '4',
            'v'),
        fps,
        frame_size,
        true);

    if (!writer.isOpened()) {
        std::cerr
            << "[ERROR] Cannot open output video: "
            << output_path
            << '\n';

        return false;
    }

    std::cout
        << "[INFO] Output video: "
        << output_path
        << '\n';

    std::cout
        << "[INFO] Output FPS: "
        << fps
        << '\n';

    return true;
}

}  // namespace

int main(int argc, char** argv) {
    // ---------------------------------------------------------
    // Command-line formats
    //
    // Video:
    //   ./build/main MODEL.rknn INPUT.mp4 [OUTPUT.mp4]
    //
    // Camera:
    //   ./build/main MODEL.rknn /dev/video0
    //                [WIDTH HEIGHT FPS [OUTPUT.mp4]]
    // ---------------------------------------------------------

    if (argc > 1 &&
        (std::string(argv[1]) == "-h" ||
         std::string(argv[1]) == "--help")) {

        print_usage(argv[0]);
        return 0;
    }

    const std::string model_path =
        argc > 1
            ? argv[1]
            : "./model/mixformer_v2_fp16.rknn";

    const std::string source =
        argc > 2
            ? argv[2]
            : "./plane.mp4";

    const bool camera_mode =
        is_camera_source(source);

    int requested_width = 640;
    int requested_height = 480;
    int requested_fps = 30;

    std::string output_path;

    if (camera_mode) {
        if (argc > 3 &&
            !parse_positive_int(
                argv[3],
                "camera width",
                requested_width)) {

            print_usage(argv[0]);
            return 1;
        }

        if (argc > 4 &&
            !parse_positive_int(
                argv[4],
                "camera height",
                requested_height)) {

            print_usage(argv[0]);
            return 1;
        }

        if (argc > 5 &&
            !parse_positive_int(
                argv[5],
                "camera FPS",
                requested_fps)) {

            print_usage(argv[0]);
            return 1;
        }

        if (argc > 6) {
            output_path = argv[6];
        }

        if (argc > 7) {
            std::cerr
                << "[ERROR] Too many camera arguments.\n";

            print_usage(argv[0]);
            return 1;
        }

    } else {
        output_path =
            argc > 3
                ? argv[3]
                : "./out/track_result_rknn.mp4";

        if (argc > 4) {
            std::cerr
                << "[ERROR] Too many video-file arguments.\n";

            print_usage(argv[0]);
            return 1;
        }
    }

    // ---------------------------------------------------------
    // Validate input paths
    // ---------------------------------------------------------

    if (!fs::exists(model_path)) {
        std::cerr
            << "[ERROR] RKNN model not found: "
            << model_path
            << '\n';

        return 1;
    }

    if (!camera_mode &&
        !fs::exists(source)) {

        std::cerr
            << "[ERROR] Input video not found: "
            << source
            << '\n';

        return 1;
    }

    if (camera_mode &&
        !fs::exists(source)) {

        std::cerr
            << "[ERROR] Camera device not found: "
            << source
            << '\n';

        return 1;
    }

    // ---------------------------------------------------------
    // Open source
    // ---------------------------------------------------------

    cv::VideoCapture capture;

    if (camera_mode) {
        std::cout
            << "[INFO] Opening V4L2 camera: "
            << source
            << '\n';

        capture.open(
            source,
            cv::CAP_V4L2);

    } else {
        std::cout
            << "[INFO] Opening video: "
            << source
            << '\n';

        capture.open(
            source,
            cv::CAP_ANY);
    }

    if (!capture.isOpened()) {
        std::cerr
            << "[ERROR] Cannot open source: "
            << source
            << '\n';

        return 1;
    }

    if (camera_mode) {
        // The current USB camera exposes YUYV.
        capture.set(
            cv::CAP_PROP_FOURCC,
            cv::VideoWriter::fourcc(
                'Y',
                'U',
                'Y',
                'V'));

        capture.set(
            cv::CAP_PROP_FRAME_WIDTH,
            requested_width);

        capture.set(
            cv::CAP_PROP_FRAME_HEIGHT,
            requested_height);

        capture.set(
            cv::CAP_PROP_FPS,
            requested_fps);

        capture.set(
            cv::CAP_PROP_BUFFERSIZE,
            1);
    }

    const int actual_width =
        static_cast<int>(
            capture.get(
                cv::CAP_PROP_FRAME_WIDTH));

    const int actual_height =
        static_cast<int>(
            capture.get(
                cv::CAP_PROP_FRAME_HEIGHT));

    double source_fps =
        capture.get(
            cv::CAP_PROP_FPS);

    if (source_fps <= 0.0 ||
        !std::isfinite(source_fps)) {

        source_fps =
            camera_mode
                ? static_cast<double>(
                    requested_fps)
                : 30.0;
    }

    const double total_frames =
        capture.get(
            cv::CAP_PROP_FRAME_COUNT);

    std::cout
        << "[INFO] Source opened successfully\n";

    std::cout
        << "[INFO] Mode: "
        << (camera_mode ? "camera" : "video")
        << '\n';

    std::cout
        << "[INFO] Resolution: "
        << actual_width
        << "x"
        << actual_height
        << '\n';

    std::cout
        << "[INFO] Source FPS: "
        << source_fps
        << '\n';

    if (!camera_mode &&
        total_frames > 0.0) {

        std::cout
            << "[INFO] Total video frames: "
            << static_cast<std::uint64_t>(
                total_frames)
            << '\n';
    }

    // ---------------------------------------------------------
    // Camera warm-up only
    // ---------------------------------------------------------

    cv::Mat frame;

    if (camera_mode) {
        std::cout
            << "[INFO] Camera warm-up...\n";

        for (int i = 0; i < 20; ++i) {
            if (!capture.read(frame) ||
                frame.empty()) {

                std::cerr
                    << "[ERROR] Camera warm-up failed\n";

                return 1;
            }
        }

        std::cout
            << "[INFO] Camera warm-up complete\n";
    }

    // ---------------------------------------------------------
    // Initialize RKNN model before ROI selection
    // ---------------------------------------------------------

    Mixformer tracker(model_path);

    if (tracker.init() != 0) {
        std::cerr
            << "[ERROR] MixFormer RKNN initialization failed\n";

        return 1;
    }

    // For video this reads frame zero. For camera it gets a
    // fresh frame after warm-up and model initialization.
    if (!capture.read(frame) ||
        frame.empty()) {

        std::cerr
            << "[ERROR] Cannot read ROI frame\n";

        return 1;
    }

    // ---------------------------------------------------------
    // Output writer
    // ---------------------------------------------------------

    cv::VideoWriter writer;

    if (!open_writer(
            writer,
            output_path,
            source_fps,
            frame.size())) {

        return 1;
    }

    // ---------------------------------------------------------
    // Select target
    // ---------------------------------------------------------

    const cv::Rect roi =
        select_roi(frame);

    if (roi.width <= 1 ||
        roi.height <= 1) {

        std::cerr
            << "[ERROR] ROI selection cancelled or invalid\n";

        return 1;
    }

    tracker.init_track(
        frame,
        make_initial_box(roi));

    std::cout
        << "[INFO] Tracking initialized\n";

    // ---------------------------------------------------------
    // FPS / benchmark state
    // ---------------------------------------------------------

    bool paused = false;
    std::uint64_t frame_index = 0;

    double tracking_ms = 0.0;
    double tracking_fps = 0.0;
    double smooth_tracking_fps = 0.0;

    double pipeline_ms = 0.0;
    double pipeline_fps = 0.0;
    double smooth_pipeline_fps = 0.0;

    constexpr double FPS_ALPHA = 0.10;
    constexpr std::uint64_t WARMUP_FRAMES = 20;

    std::uint64_t benchmark_frames = 0;
    double benchmark_tracking_seconds = 0.0;
    double benchmark_pipeline_seconds = 0.0;

    cv::namedWindow(
        WINDOW_NAME,
        cv::WINDOW_NORMAL);

    // ---------------------------------------------------------
    // Tracking loop
    // ---------------------------------------------------------

    while (true) {
        if (!paused) {
            const auto pipeline_start =
                std::chrono::steady_clock::now();

            if (!capture.read(frame) ||
                frame.empty()) {

                if (camera_mode) {
                    std::cerr
                        << "[ERROR] Camera read failed\n";
                } else {
                    std::cout
                        << "[INFO] End of input video\n";
                }

                break;
            }

            const auto tracking_start =
                std::chrono::steady_clock::now();

            const DrOBB& result =
                tracker.track(frame);

            const auto tracking_end =
                std::chrono::steady_clock::now();

            tracking_ms =
                std::chrono::duration<
                    double,
                    std::milli>(
                        tracking_end -
                        tracking_start)
                    .count();

            tracking_fps =
                tracking_ms > 0.0
                    ? 1000.0 / tracking_ms
                    : 0.0;

            const auto pipeline_end =
                std::chrono::steady_clock::now();

            pipeline_ms =
                std::chrono::duration<
                    double,
                    std::milli>(
                        pipeline_end -
                        pipeline_start)
                    .count();

            pipeline_fps =
                pipeline_ms > 0.0
                    ? 1000.0 / pipeline_ms
                    : 0.0;

            if (smooth_tracking_fps <= 0.0) {
                smooth_tracking_fps =
                    tracking_fps;
            } else {
                smooth_tracking_fps =
                    (1.0 - FPS_ALPHA) *
                        smooth_tracking_fps +
                    FPS_ALPHA *
                        tracking_fps;
            }

            if (smooth_pipeline_fps <= 0.0) {
                smooth_pipeline_fps =
                    pipeline_fps;
            } else {
                smooth_pipeline_fps =
                    (1.0 - FPS_ALPHA) *
                        smooth_pipeline_fps +
                    FPS_ALPHA *
                        pipeline_fps;
            }

            if (frame_index >=
                WARMUP_FRAMES) {

                benchmark_tracking_seconds +=
                    tracking_ms /
                    1000.0;

                benchmark_pipeline_seconds +=
                    pipeline_ms /
                    1000.0;

                ++benchmark_frames;
            }

            cv::Rect tracked(
                cvRound(
                    result.box.x0),
                cvRound(
                    result.box.y0),
                std::max(
                    1,
                    cvRound(
                        result.box.x1 -
                        result.box.x0)),
                std::max(
                    1,
                    cvRound(
                        result.box.y1 -
                        result.box.y0)));

            tracked &=
                cv::Rect(
                    0,
                    0,
                    frame.cols,
                    frame.rows);

            cv::rectangle(
                frame,
                tracked,
                cv::Scalar(
                    0,
                    255,
                    0),
                2);

            std::ostringstream score_text;
            score_text
                << "MixFormer score="
                << std::fixed
                << std::setprecision(3)
                << result.score;

            cv::putText(
                frame,
                score_text.str(),
                cv::Point(
                    tracked.x,
                    std::max(
                        20,
                        tracked.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(
                    0,
                    255,
                    0),
                2);

            std::ostringstream track_fps_text;
            track_fps_text
                << "TRACK FPS: "
                << std::fixed
                << std::setprecision(2)
                << smooth_tracking_fps;

            cv::putText(
                frame,
                track_fps_text.str(),
                cv::Point(20, 40),
                cv::FONT_HERSHEY_SIMPLEX,
                0.85,
                cv::Scalar(0, 0, 0),
                4);

            cv::putText(
                frame,
                track_fps_text.str(),
                cv::Point(20, 40),
                cv::FONT_HERSHEY_SIMPLEX,
                0.85,
                cv::Scalar(0, 255, 255),
                2);

            std::ostringstream pipeline_fps_text;
            pipeline_fps_text
                << "CAP+TRACK FPS: "
                << std::fixed
                << std::setprecision(2)
                << smooth_pipeline_fps;

            cv::putText(
                frame,
                pipeline_fps_text.str(),
                cv::Point(20, 75),
                cv::FONT_HERSHEY_SIMPLEX,
                0.70,
                cv::Scalar(0, 0, 0),
                4);

            cv::putText(
                frame,
                pipeline_fps_text.str(),
                cv::Point(20, 75),
                cv::FONT_HERSHEY_SIMPLEX,
                0.70,
                cv::Scalar(255, 255, 0),
                2);

            std::ostringstream latency_text;
            latency_text
                << "TRACK: "
                << std::fixed
                << std::setprecision(2)
                << tracking_ms
                << " ms";

            cv::putText(
                frame,
                latency_text.str(),
                cv::Point(20, 105),
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                cv::Scalar(0, 0, 0),
                4);

            cv::putText(
                frame,
                latency_text.str(),
                cv::Point(20, 105),
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                cv::Scalar(255, 255, 255),
                2);

            cv::putText(
                frame,
                "R: ROI | Space/P: pause | Q/Esc: quit",
                cv::Point(
                    10,
                    frame.rows - 15),
                cv::FONT_HERSHEY_SIMPLEX,
                0.50,
                cv::Scalar(0, 255, 255),
                1);

            if (writer.isOpened()) {
                writer.write(frame);
            }

            if ((frame_index + 1) % 30 == 0) {
                double average_tracking_fps = 0.0;
                double average_pipeline_fps = 0.0;

                if (benchmark_frames > 0 &&
                    benchmark_tracking_seconds > 0.0) {

                    average_tracking_fps =
                        static_cast<double>(
                            benchmark_frames) /
                        benchmark_tracking_seconds;
                }

                if (benchmark_frames > 0 &&
                    benchmark_pipeline_seconds > 0.0) {

                    average_pipeline_fps =
                        static_cast<double>(
                            benchmark_frames) /
                        benchmark_pipeline_seconds;
                }

                std::cout
                    << "[FPS] frame="
                    << frame_index + 1
                    << " | track="
                    << std::fixed
                    << std::setprecision(2)
                    << tracking_fps
                    << " FPS ("
                    << tracking_ms
                    << " ms)"
                    << " | cap+track="
                    << pipeline_fps
                    << " FPS"
                    << " | avg_track="
                    << average_tracking_fps
                    << " FPS"
                    << " | avg_cap+track="
                    << average_pipeline_fps
                    << " FPS\n";
            }

            ++frame_index;
        }

        cv::imshow(
            WINDOW_NAME,
            frame);

        const int key =
            cv::waitKey(
                paused ? 0 : 1) &
            0xff;

        if (key == 'q' ||
            key == 27) {

            break;
        }

        if (key == ' ' ||
            key == 'p') {

            paused =
                !paused;
        }

        if (key == 'r') {
            cv::Mat roi_frame;

            if (!capture.read(roi_frame) ||
                roi_frame.empty()) {

                std::cerr
                    << "[ERROR] Cannot read new ROI frame\n";

                continue;
            }

            const cv::Rect new_roi =
                select_roi(roi_frame);

            if (new_roi.width > 1 &&
                new_roi.height > 1) {

                tracker.init_track(
                    roi_frame,
                    make_initial_box(
                        new_roi));

                frame =
                    roi_frame.clone();

                frame_index = 0;

                tracking_ms = 0.0;
                tracking_fps = 0.0;
                smooth_tracking_fps = 0.0;

                pipeline_ms = 0.0;
                pipeline_fps = 0.0;
                smooth_pipeline_fps = 0.0;

                benchmark_frames = 0;
                benchmark_tracking_seconds = 0.0;
                benchmark_pipeline_seconds = 0.0;

                std::cout
                    << "[INFO] Tracker reinitialized\n";
            }
        }
    }

    // ---------------------------------------------------------
    // Final benchmark
    // ---------------------------------------------------------

    std::cout
        << "\n"
        << "========================================\n"
        << "       MIXFORMER RKNN BENCHMARK\n"
        << "========================================\n"
        << "Source               : "
        << source
        << '\n'
        << "Mode                 : "
        << (camera_mode ? "camera" : "video")
        << '\n'
        << "Resolution           : "
        << actual_width
        << "x"
        << actual_height
        << '\n'
        << "Source reported FPS  : "
        << source_fps
        << '\n'
        << "Processed frames     : "
        << frame_index
        << '\n'
        << "Warm-up frames       : "
        << WARMUP_FRAMES
        << '\n'
        << "Benchmark frames     : "
        << benchmark_frames
        << '\n';

    if (benchmark_frames > 0 &&
        benchmark_tracking_seconds > 0.0) {

        const double average_tracking_fps =
            static_cast<double>(
                benchmark_frames) /
            benchmark_tracking_seconds;

        const double average_tracking_ms =
            benchmark_tracking_seconds *
            1000.0 /
            static_cast<double>(
                benchmark_frames);

        std::cout
            << "Average TRACK FPS    : "
            << std::fixed
            << std::setprecision(2)
            << average_tracking_fps
            << '\n'
            << "Average TRACK ms     : "
            << average_tracking_ms
            << " ms\n";
    }

    if (benchmark_frames > 0 &&
        benchmark_pipeline_seconds > 0.0) {

        const double average_pipeline_fps =
            static_cast<double>(
                benchmark_frames) /
            benchmark_pipeline_seconds;

        std::cout
            << "Average CAP+TRACK FPS: "
            << std::fixed
            << std::setprecision(2)
            << average_pipeline_fps
            << '\n';
    }

    if (!output_path.empty()) {
        std::cout
            << "Output video         : "
            << output_path
            << '\n';
    }

    std::cout
        << "========================================\n";

    writer.release();
    capture.release();
    cv::destroyAllWindows();

    return 0;
}
