#pragma once

#include <stdint.h>

namespace flowsense {

// A fixed 8 px sampling grid covers the whole QQVGA frame with 300 reads.
// The common brightness shift is removed before counting changed samples.
class MotionGate {
public:
    static constexpr unsigned samples = 20 * 15;

    void reset() {
        ready = false;
        hold = 0;
        skipped = 0;
    }

    bool tracking() const { return hold != 0; }

    bool should_infer(const volatile uint8_t *pixels, unsigned hold_frames, unsigned check_interval,
                      bool person_visible) {
        const bool changed = detect_motion(pixels);
        if (changed || person_visible) hold = hold_frames;
        const bool infer = hold != 0 || skipped + 1 >= check_interval;
        if (hold) --hold;
        skipped = infer ? 0 : skipped + 1;
        return infer;
    }

private:
    bool detect_motion(const volatile uint8_t *pixels) {
        int16_t differences[samples];
        int sum = 0;
        unsigned sample = 0;
        for (unsigned y = 4; y < 120; y += 8) {
            for (unsigned x = 4; x < 160; x += 8) {
                const uint8_t value = pixels[y * 160 + x];
                const int difference = int(value) - previous[sample];
                differences[sample] = int16_t(difference);
                previous[sample++] = value;
                sum += difference;
            }
        }
        if (!ready) {
            ready = true;
            return true;
        }

        const int brightness = sum / int(samples);
        unsigned changed = 0;
        for (const int difference : differences) {
            const int residual = difference - brightness;
            if (residual >= 16 || residual <= -16) ++changed;
        }
        return changed >= 6;
    }

    uint8_t previous[samples] = {};
    unsigned hold = 0;
    unsigned skipped = 0;
    bool ready = false;
};

}  // namespace flowsense
