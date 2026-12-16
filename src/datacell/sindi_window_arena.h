// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "vsag/allocator.h"

namespace vsag {

// Diagnostic only. All four arrays are sized once, then remain immutable.
// Own a single private mapping so no policy can affect unrelated heap objects.
class SindiWindowArena final : public Allocator {
public:
    static char
    Mode() {
        const char* value = std::getenv("VSAG_SINDI_V2_H1");
        if (value == nullptr || *value == '\0' || std::strcmp(value, "A") == 0) {
            return 'A';
        }
        if (std::strcmp(value, "B") == 0 || std::strcmp(value, "C") == 0) {
            return *value;
        }
        throw std::invalid_argument("VSAG_SINDI_V2_H1 must be A, B or C");
    }

    static uint64_t
    AddArray(uint64_t bytes, uint64_t count, uint64_t width) {
        constexpr uint64_t limit = std::numeric_limits<std::ptrdiff_t>::max();
        constexpr uint64_t mask = alignof(std::max_align_t) - 1;
        if (bytes > limit - mask || width == 0 || count > (limit - mask - bytes) / width) {
            throw std::bad_alloc();
        }
        return bytes + ((count * width + mask) & ~mask);
    }

    explicit SindiWindowArena(uint64_t bytes) : bytes_(bytes) {
#ifdef __linux__
        auto* ptr =
            mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::system_error(errno, std::generic_category(), "SINDI H1 mmap");
        }
        base_ = static_cast<uint8_t*>(ptr);
#else
        throw std::runtime_error("SINDI H1 mapping requires Linux");
#endif
    }

    SindiWindowArena(const SindiWindowArena&) = delete;
    SindiWindowArena&
    operator=(const SindiWindowArena&) = delete;

    ~SindiWindowArena() override {
#ifdef __linux__
        munmap(base_, bytes_);
#endif
    }

    std::string
    Name() override {
        return "SindiWindowArena";
    }

    void*
    Allocate(uint64_t size) override {
        auto next = AddArray(used_, size, 1);
        if (next > bytes_) {
            throw std::bad_alloc();
        }
        auto* ptr = base_ + used_;
        used_ = next;
        return ptr;
    }

    void
    Deallocate(void*) override {
        // Released as a unit after all window vectors have been destroyed.
    }

    void*
    Reallocate(void*, uint64_t) override {
        throw std::bad_alloc();
    }

    void
    BindAllowed() {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_mbind)
        constexpr unsigned long bits = 1024;
        using Mask = std::array<unsigned long, bits / (8 * sizeof(unsigned long))>;
        Mask allowed{};
        if (syscall(
                SYS_get_mempolicy, nullptr, allowed.data(), bits, nullptr, MPOL_F_MEMS_ALLOWED) !=
            0) {
            throw std::system_error(errno, std::generic_category(), "SINDI H1 allowed nodes");
        }
        // Apply only after population. Do not request migration or restrict to a local node.
        if (syscall(SYS_mbind, base_, bytes_, MPOL_BIND, allowed.data(), bits, 0UL) != 0) {
            throw std::system_error(errno, std::generic_category(), "SINDI H1 mbind");
        }
        for (auto* addr : {base_, base_ + bytes_ - 1}) {
            int policy = -1;
            Mask actual{};
            if (syscall(SYS_get_mempolicy, &policy, actual.data(), bits, addr, MPOL_F_ADDR) != 0) {
                throw std::system_error(errno, std::generic_category(), "SINDI H1 policy readback");
            }
            if (policy != MPOL_BIND || actual != allowed) {
                throw std::runtime_error("SINDI H1 policy mismatch");
            }
        }
#else
        throw std::runtime_error("SINDI H1 requires Linux NUMA policy syscalls");
#endif
    }

private:
    uint8_t* base_{nullptr};
    uint64_t bytes_;
    uint64_t used_{0};
};
}  // namespace vsag
