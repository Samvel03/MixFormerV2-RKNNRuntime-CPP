#include "mixformer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* tensor_format_name(rknn_tensor_format format) {
    switch (format) {
        case RKNN_TENSOR_NCHW:
            return "NCHW";
        case RKNN_TENSOR_NHWC:
            return "NHWC";
        case RKNN_TENSOR_NC1HWC2:
            return "NC1HWC2";
        case RKNN_TENSOR_UNDEFINED:
            return "UNDEFINED";
        default:
            return "UNKNOWN";
    }
}

const char* tensor_type_name(rknn_tensor_type type) {
    switch (type) {
        case RKNN_TENSOR_FLOAT32:
            return "FLOAT32";
        case RKNN_TENSOR_FLOAT16:
            return "FLOAT16";
        case RKNN_TENSOR_INT8:
            return "INT8";
        case RKNN_TENSOR_UINT8:
            return "UINT8";
        case RKNN_TENSOR_INT16:
            return "INT16";
        case RKNN_TENSOR_UINT16:
            return "UINT16";
        case RKNN_TENSOR_INT32:
            return "INT32";
        case RKNN_TENSOR_UINT32:
            return "UINT32";
        case RKNN_TENSOR_INT64:
            return "INT64";
        default:
            return "UNKNOWN";
    }
}

}  // namespace

Mixformer::Mixformer(
    const std::string& model_path)
    : model_path_(model_path) {}

Mixformer::~Mixformer() {
    release();
}

int Mixformer::find_input_index(
    const std::string& name) const {

    for (const auto& attr : input_attrs_) {
        if (name == attr.name) {
            return static_cast<int>(attr.index);
        }
    }

    return -1;
}

int Mixformer::find_output_index(
    const std::string& name) const {

    for (const auto& attr : output_attrs_) {
        if (name == attr.name) {
            return static_cast<int>(attr.index);
        }
    }

    return -1;
}

void Mixformer::print_tensor_attr(
    const rknn_tensor_attr& attr,
    const char* tensor_kind) const {

    std::cout
        << "[INFO] RKNN "
        << tensor_kind
        << '['
        << attr.index
        << "] name="
        << attr.name
        << ", dims=[";

    for (uint32_t i = 0;
         i < attr.n_dims;
         ++i) {

        if (i > 0) {
            std::cout << ", ";
        }

        std::cout << attr.dims[i];
    }

    std::cout
        << "]"
        << ", elements="
        << attr.n_elems
        << ", bytes="
        << attr.size
        << ", format="
        << tensor_format_name(attr.fmt)
        << ", type="
        << tensor_type_name(attr.type)
        << ", quantization="
        << static_cast<int>(attr.qnt_type)
        << ", zero_point="
        << attr.zp
        << ", scale="
        << attr.scale
        << '\n';
}

int Mixformer::init() {
    if (is_inited_) {
        return 0;
    }

    if (model_path_.empty()) {
        std::cerr
            << "[ERROR] RKNN model path is empty.\n";

        return -1;
    }

    if (!std::filesystem::exists(model_path_)) {
        std::cerr
            << "[ERROR] RKNN model was not found: "
            << model_path_
            << '\n';

        return -1;
    }

    // size == 0 means that the model argument is a file path.
    int ret =
        rknn_init(
            &rknn_ctx_,
            const_cast<char*>(model_path_.c_str()),
            0,
            0,
            nullptr);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[ERROR] rknn_init failed for model '"
            << model_path_
            << "', error="
            << ret
            << '\n';

        rknn_ctx_ = 0;
        return -1;
    }

    // ---------------------------------------------------------
    // Runtime and driver versions
    // ---------------------------------------------------------

    rknn_sdk_version sdk_version{};

    ret =
        rknn_query(
            rknn_ctx_,
            RKNN_QUERY_SDK_VERSION,
            &sdk_version,
            sizeof(sdk_version));

    if (ret == RKNN_SUCC) {
        std::cout
            << "[INFO] RKNN API version: "
            << sdk_version.api_version
            << '\n';

        std::cout
            << "[INFO] RKNN driver version: "
            << sdk_version.drv_version
            << '\n';
    } else {
        std::cerr
            << "[WARN] RKNN_QUERY_SDK_VERSION failed, error="
            << ret
            << '\n';
    }

    // RK3588 has three NPU cores. Failure is non-fatal because the
    // runtime can continue with its default automatic core policy.
    ret =
        rknn_set_core_mask(
            rknn_ctx_,
            RKNN_NPU_CORE_0_1_2);

    if (ret == RKNN_SUCC) {
        std::cout
            << "[INFO] RKNN NPU core mask: CORE_0_1_2\n";
    } else {
        std::cerr
            << "[WARN] rknn_set_core_mask(CORE_0_1_2) failed, "
               "continuing with the runtime default, error="
            << ret
            << '\n';
    }

    // ---------------------------------------------------------
    // Input/output metadata
    // ---------------------------------------------------------

    io_num_ = {};

    ret =
        rknn_query(
            rknn_ctx_,
            RKNN_QUERY_IN_OUT_NUM,
            &io_num_,
            sizeof(io_num_));

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[ERROR] RKNN_QUERY_IN_OUT_NUM failed, error="
            << ret
            << '\n';

        release();
        return -1;
    }

    std::cout
        << "[INFO] RKNN model loaded: "
        << model_path_
        << '\n';

    std::cout
        << "[INFO] RKNN input count: "
        << io_num_.n_input
        << '\n';

    std::cout
        << "[INFO] RKNN output count: "
        << io_num_.n_output
        << '\n';

    if (io_num_.n_input != 3 ||
        io_num_.n_output != 2) {

        std::cerr
            << "[ERROR] Expected exactly 3 inputs and 2 outputs, but got "
            << io_num_.n_input
            << " inputs and "
            << io_num_.n_output
            << " outputs.\n";

        release();
        return -1;
    }

    input_attrs_.assign(
        io_num_.n_input,
        rknn_tensor_attr{});

    for (uint32_t i = 0;
         i < io_num_.n_input;
         ++i) {

        input_attrs_[i].index = i;

        ret =
            rknn_query(
                rknn_ctx_,
                RKNN_QUERY_INPUT_ATTR,
                &input_attrs_[i],
                sizeof(rknn_tensor_attr));

        if (ret != RKNN_SUCC) {
            std::cerr
                << "[ERROR] RKNN_QUERY_INPUT_ATTR failed for input "
                << i
                << ", error="
                << ret
                << '\n';

            release();
            return -1;
        }

        print_tensor_attr(
            input_attrs_[i],
            "input");
    }

    output_attrs_.assign(
        io_num_.n_output,
        rknn_tensor_attr{});

    for (uint32_t i = 0;
         i < io_num_.n_output;
         ++i) {

        output_attrs_[i].index = i;

        ret =
            rknn_query(
                rknn_ctx_,
                RKNN_QUERY_OUTPUT_ATTR,
                &output_attrs_[i],
                sizeof(rknn_tensor_attr));

        if (ret != RKNN_SUCC) {
            std::cerr
                << "[ERROR] RKNN_QUERY_OUTPUT_ATTR failed for output "
                << i
                << ", error="
                << ret
                << '\n';

            release();
            return -1;
        }

        print_tensor_attr(
            output_attrs_[i],
            "output");
    }

    // Resolve tensor positions by semantic names instead of relying on
    // the order produced by model conversion.
    img_t_input_index_ =
        find_input_index("img_t");

    img_ot_input_index_ =
        find_input_index("img_ot");

    img_search_input_index_ =
        find_input_index("img_search");

    pred_boxes_output_index_ =
        find_output_index("pred_boxes");

    pred_scores_output_index_ =
        find_output_index("pred_scores");

    if (img_t_input_index_ < 0 ||
        img_ot_input_index_ < 0 ||
        img_search_input_index_ < 0 ||
        pred_boxes_output_index_ < 0 ||
        pred_scores_output_index_ < 0) {

        std::cerr
            << "[ERROR] The RKNN model does not expose the expected "
               "MixFormer tensor names:\n"
               "        inputs : img_t, img_ot, img_search\n"
               "        outputs: pred_boxes, pred_scores\n";

        release();
        return -1;
    }

    const size_t expected_template_elements =
        static_cast<size_t>(3) *
        static_cast<size_t>(cfg_.template_size) *
        static_cast<size_t>(cfg_.template_size);

    const size_t expected_search_elements =
        static_cast<size_t>(3) *
        static_cast<size_t>(cfg_.search_size) *
        static_cast<size_t>(cfg_.search_size);

    const auto validate_input_elements =
        [&](int index,
            size_t expected,
            const char* name) -> bool {

        const size_t actual =
            input_attrs_[static_cast<size_t>(index)].n_elems;

        if (actual != expected) {
            std::cerr
                << "[ERROR] Unexpected element count for RKNN input '"
                << name
                << "': expected "
                << expected
                << ", model reports "
                << actual
                << '\n';

            return false;
        }

        return true;
    };

    if (!validate_input_elements(
            img_t_input_index_,
            expected_template_elements,
            "img_t") ||
        !validate_input_elements(
            img_ot_input_index_,
            expected_template_elements,
            "img_ot") ||
        !validate_input_elements(
            img_search_input_index_,
            expected_search_elements,
            "img_search")) {

        release();
        return -1;
    }

    if (output_attrs_[static_cast<size_t>(
            pred_boxes_output_index_)].n_elems < 4 ||
        output_attrs_[static_cast<size_t>(
            pred_scores_output_index_)].n_elems < 1) {

        std::cerr
            << "[ERROR] RKNN output tensors have unexpected sizes.\n";

        release();
        return -1;
    }

    const size_t template_elements =
        static_cast<size_t>(cfg_.template_size) *
        static_cast<size_t>(cfg_.template_size) *
        3U;

    const size_t search_elements =
        static_cast<size_t>(cfg_.search_size) *
        static_cast<size_t>(cfg_.search_size) *
        3U;

    // Allocate all reusable host buffers once. The template buffers
    // are filled in init_track(); only search_input_data_ is updated
    // on every tracked frame.
    initial_template_data_.resize(template_elements);
    online_template_data_.resize(template_elements);
    search_input_data_.resize(search_elements);

    output_boxes_.resize(
        output_attrs_[static_cast<size_t>(
            pred_boxes_output_index_)].n_elems);

    output_scores_.resize(
        output_attrs_[static_cast<size_t>(
            pred_scores_output_index_)].n_elems);

    is_inited_ = true;

    return 0;
}

void Mixformer::init_track(
    const cv::Mat& img,
    const DrOBB& bbox) {

    is_track_inited_ = false;

    if (!is_inited_ ||
        img.empty()) {

        return;
    }

    float resize_factor =
        1.0f;

    sample_target(
        img,
        initial_template_,
        bbox.box,
        cfg_.template_factor,
        cfg_.template_size,
        resize_factor);

    online_template_ =
        initial_template_.clone();

    best_online_template_ =
        initial_template_.clone();

    try {
        // The initial template remains fixed for the complete tracking
        // session, so normalize it only once.
        make_tensor_data(
            initial_template_,
            initial_template_data_);

        // At tracker initialization the online template is identical to
        // the initial template. Copy the already-normalized NHWC tensor
        // instead of preprocessing the same image a second time.
        if (online_template_data_.size() !=
            initial_template_data_.size()) {

            online_template_data_.resize(
                initial_template_data_.size());
        }

        std::copy(
            initial_template_data_.begin(),
            initial_template_data_.end(),
            online_template_data_.begin());

    } catch (const std::exception& e) {
        std::cerr
            << "[ERROR] MixFormer template preprocessing failed: "
            << e.what()
            << '\n';

        return;
    }

    state_ =
        bbox.box;

    object_box_ =
        bbox;

    frame_id_ =
        0;

    max_pred_score_ =
        -1.0f;

    last_npu_ms_ =
        0.0;

    last_npu_fps_ =
        0.0;

    last_backend_ms_ =
        0.0;

    last_backend_fps_ =
        0.0;

    is_track_inited_ =
        true;
}

void Mixformer::make_tensor_data(
    const cv::Mat& patch,
    std::vector<float>& tensor) const {

    if (patch.cols != patch.rows ||
        (patch.cols != cfg_.template_size &&
         patch.cols != cfg_.search_size)) {

        throw std::runtime_error(
            "Unexpected MixFormer patch dimensions");
    }

    cv::Mat rgb;

    cv::cvtColor(
        patch,
        rgb,
        cv::COLOR_BGR2RGB);

    rgb.convertTo(
        rgb,
        CV_32FC3,
        1.0 / 255.0);

    // RGB ImageNet normalization.
    const std::array<float, 3> mean = {
        0.485f,
        0.456f,
        0.406f
    };

    const std::array<float, 3> stddev = {
        0.229f,
        0.224f,
        0.225f
    };

    const int height =
        rgb.rows;

    const int width =
        rgb.cols;

    const size_t required_elements =
        static_cast<size_t>(height) *
        static_cast<size_t>(width) *
        3U;

    // resize() does not allocate after the first call while the required
    // size remains unchanged. This lets the search tensor reuse the same
    // host allocation on every frame.
    if (tensor.size() != required_elements) {
        tensor.resize(required_elements);
    }

    // RKNN exposes these model inputs as NHWC:
    //
    //   [1, 112, 112, 3]
    //   [1, 224, 224, 3]
    //
    // Therefore the source buffer is interleaved normalized RGB:
    //
    //   R0, G0, B0, R1, G1, B1, ...
    for (int y = 0;
         y < height;
         ++y) {

        const auto* row =
            rgb.ptr<cv::Vec3f>(y);

        for (int x = 0;
             x < width;
             ++x) {

            const size_t pixel_index =
                static_cast<size_t>(y) *
                    static_cast<size_t>(width) +
                static_cast<size_t>(x);

            const size_t base =
                pixel_index *
                3U;

            tensor[base + 0U] =
                (row[x][0] - mean[0]) /
                stddev[0];

            tensor[base + 1U] =
                (row[x][1] - mean[1]) /
                stddev[1];

            tensor[base + 2U] =
                (row[x][2] - mean[2]) /
                stddev[2];
        }
    }
}

void Mixformer::sample_target(
    const cv::Mat& image,
    cv::Mat& crop,
    const DrBBox& target_box,
    float area_factor,
    int output_size,
    float& resize_factor) const {

    const float width =
        std::max(
            1.0f,
            target_box.x1 -
            target_box.x0);

    const float height =
        std::max(
            1.0f,
            target_box.y1 -
            target_box.y0);

    const int crop_size =
        std::max(
            2,
            static_cast<int>(
                std::ceil(
                    std::sqrt(
                        width *
                        height) *
                    area_factor)));

    const float cx =
        0.5f *
        (target_box.x0 +
         target_box.x1);

    const float cy =
        0.5f *
        (target_box.y0 +
         target_box.y1);

    const int x1 =
        static_cast<int>(
            std::round(
                cx -
                crop_size * 0.5f));

    const int y1 =
        static_cast<int>(
            std::round(
                cy -
                crop_size * 0.5f));

    const int x2 =
        x1 +
        crop_size;

    const int y2 =
        y1 +
        crop_size;

    const int left =
        std::max(
            0,
            -x1);

    const int top =
        std::max(
            0,
            -y1);

    const int right =
        std::max(
            0,
            x2 -
            image.cols);

    const int bottom =
        std::max(
            0,
            y2 -
            image.rows);

    const int rx1 =
        std::max(
            0,
            x1);

    const int ry1 =
        std::max(
            0,
            y1);

    const int rx2 =
        std::min(
            image.cols,
            x2);

    const int ry2 =
        std::min(
            image.rows,
            y2);

    if (rx2 <= rx1 ||
        ry2 <= ry1) {

        crop =
            cv::Mat::zeros(
                output_size,
                output_size,
                CV_8UC3);

    } else {

        const cv::Mat roi =
            image(
                cv::Rect(
                    rx1,
                    ry1,
                    rx2 - rx1,
                    ry2 - ry1));

        cv::copyMakeBorder(
            roi,
            crop,
            top,
            bottom,
            left,
            right,
            cv::BORDER_CONSTANT,
            cv::Scalar(
                0,
                0,
                0));

        cv::resize(
            crop,
            crop,
            cv::Size(
                output_size,
                output_size));
    }

    resize_factor =
        static_cast<float>(
            output_size) /
        static_cast<float>(
            crop_size);
}

int Mixformer::infer(
    const std::vector<float>& template_data,
    const std::vector<float>& online_template_data,
    const std::vector<float>& search_data) {

    if (!is_inited_ ||
        rknn_ctx_ == 0) {

        std::cerr
            << "[ERROR] RKNN inference requested before model initialization.\n";

        return -1;
    }

    const size_t expected_template_elements =
        static_cast<size_t>(3) *
        static_cast<size_t>(cfg_.template_size) *
        static_cast<size_t>(cfg_.template_size);

    const size_t expected_search_elements =
        static_cast<size_t>(3) *
        static_cast<size_t>(cfg_.search_size) *
        static_cast<size_t>(cfg_.search_size);

    if (template_data.size() != expected_template_elements ||
        online_template_data.size() != expected_template_elements ||
        search_data.size() != expected_search_elements) {

        std::cerr
            << "[ERROR] Invalid RKNN input buffer sizes. "
            << "img_t="
            << template_data.size()
            << ", img_ot="
            << online_template_data.size()
            << ", img_search="
            << search_data.size()
            << '\n';

        return -1;
    }

    std::array<rknn_input, 3> inputs{};

    const auto configure_input =
        [&](int tensor_index,
            const std::vector<float>& data) {

        rknn_input& input =
            inputs[static_cast<size_t>(tensor_index)];

        input.index =
            static_cast<uint32_t>(tensor_index);

        input.buf =
            const_cast<float*>(data.data());

        input.size =
            static_cast<uint32_t>(
                data.size() *
                sizeof(float));

        input.pass_through =
            0;

        input.type =
            RKNN_TENSOR_FLOAT32;

        input.fmt =
            RKNN_TENSOR_NHWC;
    };

    configure_input(
        img_t_input_index_,
        template_data);

    configure_input(
        img_ot_input_index_,
        online_template_data);

    configure_input(
        img_search_input_index_,
        search_data);

    const auto backend_start =
        std::chrono::steady_clock::now();

    int ret =
        rknn_inputs_set(
            rknn_ctx_,
            io_num_.n_input,
            inputs.data());

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[ERROR] rknn_inputs_set failed, error="
            << ret
            << '\n';

        return -1;
    }

    ret =
        rknn_run(
            rknn_ctx_,
            nullptr);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[ERROR] rknn_run failed, error="
            << ret
            << '\n';

        return -1;
    }

    std::array<rknn_output, 2> outputs{};

    for (uint32_t i = 0;
         i < io_num_.n_output;
         ++i) {

        outputs[i].index =
            i;

        outputs[i].want_float =
            1;

        outputs[i].is_prealloc =
            0;
    }

    ret =
        rknn_outputs_get(
            rknn_ctx_,
            io_num_.n_output,
            outputs.data(),
            nullptr);

    if (ret != RKNN_SUCC) {
        std::cerr
            << "[ERROR] rknn_outputs_get failed, error="
            << ret
            << '\n';

        return -1;
    }

    bool outputs_acquired =
        true;

    const auto release_outputs =
        [&]() {

        if (!outputs_acquired) {
            return;
        }

        const int release_ret =
            rknn_outputs_release(
                rknn_ctx_,
                io_num_.n_output,
                outputs.data());

        if (release_ret != RKNN_SUCC) {
            std::cerr
                << "[WARN] rknn_outputs_release failed, error="
                << release_ret
                << '\n';
        }

        outputs_acquired =
            false;
    };

    // Query the NPU graph execution time before releasing outputs.
    rknn_perf_run perf{};

    ret =
        rknn_query(
            rknn_ctx_,
            RKNN_QUERY_PERF_RUN,
            &perf,
            sizeof(perf));

    if (ret == RKNN_SUCC &&
        perf.run_duration > 0) {

        last_npu_ms_ =
            static_cast<double>(
                perf.run_duration) /
            1000.0;

        last_npu_fps_ =
            1000.0 /
            last_npu_ms_;

    } else {

        last_npu_ms_ =
            0.0;

        last_npu_fps_ =
            0.0;
    }

    const rknn_output& box_output =
        outputs[static_cast<size_t>(
            pred_boxes_output_index_)];

    const rknn_output& score_output =
        outputs[static_cast<size_t>(
            pred_scores_output_index_)];

    if (box_output.buf == nullptr ||
        score_output.buf == nullptr) {

        std::cerr
            << "[ERROR] RKNN returned a null output buffer.\n";

        release_outputs();
        return -1;
    }

    const size_t box_count =
        output_attrs_[static_cast<size_t>(
            pred_boxes_output_index_)].n_elems;

    const size_t score_count =
        output_attrs_[static_cast<size_t>(
            pred_scores_output_index_)].n_elems;

    if (box_count < 4 ||
        score_count < 1) {

        std::cerr
            << "[ERROR] Unexpected RKNN output element counts. "
            << "boxes="
            << box_count
            << ", scores="
            << score_count
            << '\n';

        release_outputs();
        return -1;
    }

    const auto* box_ptr =
        static_cast<const float*>(
            box_output.buf);

    const auto* score_ptr =
        static_cast<const float*>(
            score_output.buf);

    if (output_boxes_.size() != box_count) {
        output_boxes_.resize(box_count);
    }

    if (output_scores_.size() != score_count) {
        output_scores_.resize(score_count);
    }

    std::copy_n(
        box_ptr,
        box_count,
        output_boxes_.begin());

    std::copy_n(
        score_ptr,
        score_count,
        output_scores_.begin());

    release_outputs();

    const auto backend_end =
        std::chrono::steady_clock::now();

    last_backend_ms_ =
        std::chrono::duration<double, std::milli>(
            backend_end - backend_start)
            .count();

    last_backend_fps_ =
        last_backend_ms_ > 0.0
            ? 1000.0 / last_backend_ms_
            : 0.0;

    // Avoid printing on every frame because console output can reduce
    // measured tracking performance.
    if (frame_id_ == 1 ||
        frame_id_ % 30 == 0) {

        std::cout
            << std::fixed
            << std::setprecision(2)
            << "[PERF] frame="
            << frame_id_;

        if (last_npu_ms_ > 0.0) {
            std::cout
                << ", NPU="
                << last_npu_ms_
                << " ms ("
                << last_npu_fps_
                << " FPS)";
        }

        std::cout
            << ", RKNN backend="
            << last_backend_ms_
            << " ms ("
            << last_backend_fps_
            << " FPS)\n";
    }

    return 0;
}

void Mixformer::map_box_back(
    DrBBox& box,
    float resize_factor) const {

    const float previous_cx =
        0.5f *
        (state_.x0 +
         state_.x1);

    const float previous_cy =
        0.5f *
        (state_.y0 +
         state_.y1);

    const float half_search =
        0.5f *
        cfg_.search_size /
        resize_factor;

    const float search_width =
        box.x1 -
        box.x0;

    const float search_height =
        box.y1 -
        box.y0;

    const float search_cx =
        0.5f *
        (box.x0 +
         box.x1);

    const float search_cy =
        0.5f *
        (box.y0 +
         box.y1);

    const float real_cx =
        previous_cx -
        half_search +
        search_cx /
        resize_factor;

    const float real_cy =
        previous_cy -
        half_search +
        search_cy /
        resize_factor;

    const float real_width =
        search_width /
        resize_factor;

    const float real_height =
        search_height /
        resize_factor;

    box.x0 =
        real_cx -
        0.5f *
        real_width;

    box.y0 =
        real_cy -
        0.5f *
        real_height;

    box.x1 =
        real_cx +
        0.5f *
        real_width;

    box.y1 =
        real_cy +
        0.5f *
        real_height;
}

void Mixformer::clip_box(
    DrBBox& box,
    int height,
    int width,
    int margin) {

    box.x0 =
        std::clamp(
            box.x0,
            0.0f,
            static_cast<float>(
                std::max(
                    0,
                    width - margin)));

    box.y0 =
        std::clamp(
            box.y0,
            0.0f,
            static_cast<float>(
                std::max(
                    0,
                    height - margin)));

    box.x1 =
        std::clamp(
            box.x1,
            static_cast<float>(
                margin),
            static_cast<float>(
                width));

    box.y1 =
        std::clamp(
            box.y1,
            static_cast<float>(
                margin),
            static_cast<float>(
                height));
}

int Mixformer::postprocess(
    const cv::Mat& img,
    float resize_factor) {

    if (output_boxes_.size() < 4 ||
        output_scores_.empty()) {

        return -1;
    }

    // MixFormer output order:
    // normalized center-x, center-y, width, height.
    const float cx =
        output_boxes_[0] *
        cfg_.search_size;

    const float cy =
        output_boxes_[1] *
        cfg_.search_size;

    const float width =
        output_boxes_[2] *
        cfg_.search_size;

    const float height =
        output_boxes_[3] *
        cfg_.search_size;

    DrBBox predicted;

    predicted.x0 =
        cx -
        0.5f *
        width;

    predicted.y0 =
        cy -
        0.5f *
        height;

    predicted.x1 =
        cx +
        0.5f *
        width;

    predicted.y1 =
        cy +
        0.5f *
        height;

    map_box_back(
        predicted,
        resize_factor);

    clip_box(
        predicted,
        img.rows,
        img.cols,
        10);

    object_box_.box =
        predicted;

    object_box_.score =
        output_scores_[0];

    object_box_.class_id =
        0;

    state_ =
        predicted;

    max_pred_score_ *=
        max_score_decay_;

    if (object_box_.score > 0.5f &&
        object_box_.score >
            max_pred_score_) {

        float template_resize =
            1.0f;

        sample_target(
            img,
            best_online_template_,
            state_,
            cfg_.template_factor,
            cfg_.template_size,
            template_resize);

        max_pred_score_ =
            object_box_.score;
    }

    if (frame_id_ > 0 &&
        frame_id_ %
            cfg_.update_interval ==
            0) {

        online_template_ =
            best_online_template_.clone();

        // The online template changes only at update_interval. Refresh
        // its normalized NHWC cache here instead of every frame.
        make_tensor_data(
            online_template_,
            online_template_data_);

        max_pred_score_ =
            -1.0f;
    }

    return 0;
}

const DrOBB&
Mixformer::track(
    const cv::Mat& img) {

    if (!is_inited_ ||
        !is_track_inited_ ||
        img.empty()) {

        return object_box_;
    }

    ++frame_id_;

    float resize_factor =
        1.0f;

    cv::Mat search_patch;

    sample_target(
        img,
        search_patch,
        state_,
        cfg_.search_factor,
        cfg_.search_size,
        resize_factor);

    try {
        // initial_template_data_ is fixed for the tracking session.
        // online_template_data_ changes only at update_interval.
        // Only the search crop must be normalized every frame.
        make_tensor_data(
            search_patch,
            search_input_data_);

        if (infer(
                initial_template_data_,
                online_template_data_,
                search_input_data_) == 0) {

            postprocess(
                img,
                resize_factor);
        }

    } catch (const std::exception& e) {

        std::cerr
            << "[ERROR] MixFormer preprocessing failed: "
            << e.what()
            << '\n';
    }

    return object_box_;
}

int Mixformer::release() {
    int result =
        0;

    if (rknn_ctx_ != 0) {
        const int ret =
            rknn_destroy(
                rknn_ctx_);

        if (ret != RKNN_SUCC) {
            std::cerr
                << "[WARN] rknn_destroy failed, error="
                << ret
                << '\n';

            result =
                -1;
        }

        rknn_ctx_ =
            0;
    }

    initial_template_.release();
    online_template_.release();
    best_online_template_.release();

    initial_template_data_.clear();
    online_template_data_.clear();
    search_input_data_.clear();

    output_boxes_.clear();
    output_scores_.clear();

    input_attrs_.clear();
    output_attrs_.clear();

    io_num_ = {};

    img_t_input_index_ =
        -1;

    img_ot_input_index_ =
        -1;

    img_search_input_index_ =
        -1;

    pred_boxes_output_index_ =
        -1;

    pred_scores_output_index_ =
        -1;

    state_ = {};
    object_box_ = {};

    frame_id_ =
        0;

    max_pred_score_ =
        -1.0f;

    last_npu_ms_ =
        0.0;

    last_npu_fps_ =
        0.0;

    last_backend_ms_ =
        0.0;

    last_backend_fps_ =
        0.0;

    is_inited_ =
        false;

    is_track_inited_ =
        false;

    return result;
}
