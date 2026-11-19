/* ai_replay: run the detector on a stored RGB frame and print the result JSON.
 *
 * The camera is not involved, so the output depends only on the frame, the model and the
 * detector code. Use it to check that a change (or a new chip's NPU port) still produces the
 * same detections: run it before and after and diff the output.
 *
 *   ai_replay [options] <frame.rgb> <w> <h> <out_w> <out_h> <conf> <nms> <clip_prompts.bin> <model>...
 *
 *   frame.rgb   packed RGB888, w*h*3 bytes (same layout as the platform's AI frame tap)
 *   out_w/out_h size of the picture the boxes are reported in (the encoded stream size)
 *   model       a name from the platform's model registry, e.g. yolo11n pose clip
 *
 * Options for the open-vocabulary model ("clip"):
 *   --clip-thresh <cos>   similarity a prompt needs to be reported (default 0.19)
 *   --clip-top <n>        report up to n prompts instead of 5
 *   --clip-map            attach the per-cell similarity map to each result
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

#include "core/ai/ai_detector.hpp"
#include "hal/npu.h"

int main(int argc, char *argv[]) {
    float clip_thresh = -1.0f;
    int clip_top = 0;
    bool clip_map = false;
    const char *prog = argv[0];
    while (argc > 1 && strncmp(argv[1], "--", 2) == 0) {
        if (strcmp(argv[1], "--clip-map") == 0) {
            clip_map = true;
            argv += 1; argc -= 1;
        } else if (strcmp(argv[1], "--clip-thresh") == 0 && argc > 2) {
            clip_thresh = (float)atof(argv[2]);
            argv += 2; argc -= 2;
        } else if (strcmp(argv[1], "--clip-top") == 0 && argc > 2) {
            clip_top = atoi(argv[2]);
            argv += 2; argc -= 2;
        } else {
            fprintf(stderr, "unknown option %s\n", argv[1]);
            return 2;
        }
    }
    if (argc < 10) {
        fprintf(stderr,
                "usage: %s [--clip-thresh cos] [--clip-top n] [--clip-map] "
                "<frame.rgb> <w> <h> <out_w> <out_h> <conf> <nms> <clip_prompts.bin> <model>...\n",
                prog);
        return 2;
    }
    const char *frame_path = argv[1];
    int w = atoi(argv[2]);
    int h = atoi(argv[3]);
    int out_w = atoi(argv[4]);
    int out_h = atoi(argv[5]);
    float conf = (float)atof(argv[6]);
    float nms = (float)atof(argv[7]);
    const char *clip_path = argv[8];
    if (w <= 0 || h <= 0 || out_w <= 0 || out_h <= 0) {
        fprintf(stderr, "bad frame or output size\n");
        return 2;
    }

    std::vector<uint8_t> rgb((size_t)w * (size_t)h * 3);
    FILE *fp = fopen(frame_path, "rb");
    if (!fp || fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) {
        fprintf(stderr, "cannot read %zu bytes from %s\n", rgb.size(), frame_path);
        if (fp) fclose(fp);
        return 2;
    }
    fclose(fp);

    AiDetector det;
    det.load_clip_prompts(clip_path);
    if (clip_thresh >= 0.0f) det.clip_set_thresh(clip_thresh);
    if (clip_top > 0) det.clip_set_top(clip_top);
    det.clip_set_map(clip_map);

    int failed = 0;
    for (int i = 9; i < argc; i++) {
        const char *name = argv[i];
        const char *path = hal_npu_model_path(name);
        if (!path || !det.load_model(name, path)) {
            printf("MODEL %s LOAD_FAILED\n", name);
            failed++;
            continue;
        }
        /* Two passes: the second one shows whether any state leaks between frames. */
        for (int pass = 0; pass < 2; pass++) {
            std::vector<DetBox> dets;
            SegMask seg;
            double infer_ms = 0.0;
            bool ok = det.detect_rgb_packed(rgb.data(), w, h, w * 3, out_w, out_h,
                                            conf, nms, dets, infer_ms, &seg);
            fprintf(stderr, "%s pass %d: %s, %zu dets, %.1f ms\n",
                    name, pass, ok ? "ok" : "FAILED", dets.size(), infer_ms);
            /* ts and infer_ms are fixed so that the line is reproducible. */
            std::string js = AiDetector::to_json(0, det.model_name(), out_w, out_h, 0.0, dets, &seg);
            printf("RESULT %s pass=%d ok=%d %s", name, pass, ok ? 1 : 0, js.c_str());
        }
        fflush(stdout);
    }
    det.unload();
    return failed ? 1 : 0;
}
