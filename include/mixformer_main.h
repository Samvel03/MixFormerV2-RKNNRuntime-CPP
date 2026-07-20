#ifndef MIXFORMER_H
#define MIXFORMER_H

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "rknn_api.h"

struct DrBBox {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

struct DrOBB {
    DrBBox box;
    float score = 0.0f;
    int class_id = 0;
};

struct Config {
    float template_factor = 2.0f;
    float search_factor = 4.5f;
    int template_size = 112;
    int search_size = 224;
    int update_interval = 200;
};

class Mixformer {
public:
    explicit Mixformer(const std::string& model_path);
    ~Mixformer();

    int init();

    void init_track(
        const cv::Mat& img,
        const DrOBB& bbox);

    const DrOBB& track(
        const cv::Mat& img);

    int release();

private:
    std::vector<float> make_tensor_data(
        const cv::Mat& patch) const;

    int infer(
        const std::vector<float>& template_data,
        const std::vector<float>& online_template_data,
        const std::vector<float>& search_data);

    int postprocess(
        const cv::Mat& img,
        float resize_factor);

    void sample_target(
        const cv::Mat& image,
        cv::Mat& crop,
        const DrBBox& target_box,
        float area_factor,
        int output_size,
        float& resize_factor) const;

    void map_box_back(
        DrBBox& box,
        float resize_factor) const;

    static void clip_box(
        DrBBox& box,
        int height,
        int width,
        int margin);

    int find_input_index(
        const std::string& name) const;

    int find_output_index(
        const std::string& name) const;

    void print_tensor_attr(
        const rknn_tensor_attr& attr,
        const char* tensor_kind) const;

private:
    // ========================================================
    // Model configuration
    // ========================================================

    std::string model_path_;
    Config cfg_;

    // ========================================================
    // RKNN Runtime
    // ========================================================

    rknn_context rknn_ctx_ = 0;

    rknn_input_output_num io_num_{};

    std::vector<rknn_tensor_attr> input_attrs_;
    std::vector<rknn_tensor_attr> output_attrs_;

    // Semantic RKNN tensor indices.
    //
    // We resolve these from tensor names during init().
    // Do not assume RKNN preserves ONNX input/output order.

    int img_t_input_index_ = -1;
    int img_ot_input_index_ = -1;
    int img_search_input_index_ = -1;

    int pred_boxes_output_index_ = -1;
    int pred_scores_output_index_ = -1;

    // ========================================================
    // Runtime state
    // ========================================================

    bool is_inited_ = false;
    bool is_track_inited_ = false;

    DrBBox state_;
    DrOBB object_box_;

    // ========================================================
    // MixFormer templates
    // ========================================================

    cv::Mat initial_template_;
    cv::Mat online_template_;
    cv::Mat best_online_template_;

    // Cached normalized NCHW FP32 tensors.
    //
    // initial_template_data_ changes only when the tracker
    // is initialized/reinitialized.
    //
    // online_template_data_ changes only when the online
    // template is updated.

    std::vector<float> initial_template_data_;
    std::vector<float> online_template_data_;

    // ========================================================
    // RKNN model outputs
    // ========================================================

    std::vector<float> output_boxes_;
    std::vector<float> output_scores_;

    // ========================================================
    // Tracker state
    // ========================================================

    int frame_id_ = 0;

    float max_pred_score_ = -1.0f;
    float max_score_decay_ = 1.0f;

    // ========================================================
    // RKNN performance statistics
    // ========================================================

    double last_npu_ms_ = 0.0;
    double last_npu_fps_ = 0.0;

    double last_backend_ms_ = 0.0;
    double last_backend_fps_ = 0.0;
};

#endif
