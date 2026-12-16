// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>

namespace vsag {

struct SindiV2LockProfile {
    uint64_t before_ns{0};
    uint64_t wait_ns{0};
    uint64_t add_ns{0};
    uint64_t sort_ns{0};
    uint64_t memory_ns{0};
    uint64_t max_hold_ns{0};
    uint32_t count{0};
    bool truncated{false};
    bool recorded{false};
};

// Accessed only under this index's global_mutex_. The writer ends its interval
// just before releasing the exclusive lock. Readers inspect completed spans
// after acquiring the shared lock, without logging or allocating inside Add.
class SindiV2AddHistory {
public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    struct Span {
        Time begin;
        Time sort;
        Time memory;
        Time after_memory;
        Time end;
    };

    void
    Record(const Span& span) noexcept {
        if (size_ == spans_.size()) {
            discarded_end_ = spans_[next_].end;
        } else {
            ++size_;
        }
        spans_[next_] = span;
        next_ = (next_ + 1) % spans_.size();
    }

    class Writer {
    public:
        explicit Writer(SindiV2AddHistory& history) : history_(history) {
            span.begin = Clock::now();
        }
        Writer(const Writer&) = delete;
        Writer&
        operator=(const Writer&) = delete;

        ~Writer() {
            span.end = Clock::now();
            history_.Record(span);
        }
        Span span{};

    private:
        SindiV2AddHistory& history_;
    };

    SindiV2LockProfile
    Measure(Time entry, Time start, Time acquired) const noexcept {
        SindiV2LockProfile result;
        result.recorded = true;
        result.before_ns = elapsed(entry, start);
        result.wait_ns = elapsed(start, acquired);
        result.truncated = discarded_end_ > start;
        auto overlap = [&](Time left, Time right) {
            return elapsed(std::max(start, left), std::min(acquired, right));
        };
        for (size_t i = 0; i < size_; ++i) {
            const auto& s = spans_[(next_ + spans_.size() - 1 - i) % spans_.size()];
            if (s.end <= start) {
                break;
            }
            const auto duration = overlap(s.begin, s.end);
            if (duration == 0) {
                continue;
            }
            ++result.count;
            result.add_ns += duration;
            result.max_hold_ns = std::max(result.max_hold_ns, elapsed(s.begin, s.end));
            // An exception may leave the current phase without its end marker.
            if (s.sort != Time{}) {
                result.sort_ns += overlap(s.sort, s.memory == Time{} ? s.end : s.memory);
            }
            if (s.memory != Time{}) {
                result.memory_ns +=
                    overlap(s.memory, s.after_memory == Time{} ? s.end : s.after_memory);
            }
        }
        return result;
    }

private:
    static uint64_t
    elapsed(Time a, Time b) noexcept {
        return b > a ? std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count() : 0;
    }
    std::array<Span, 16> spans_{};
    size_t size_{0};
    size_t next_{0};
    Time discarded_end_{Time::min()};
};
}  // namespace vsag
