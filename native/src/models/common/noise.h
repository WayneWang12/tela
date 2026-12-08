#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::noise {

// Counter-based Philox 4x32-10 turned into standard normals by Box-Muller. Being counter-based, a
// seed and an index give the same draw on any machine and in any order, which is what makes a seed
// reproducible; `stream` keeps independent draws of one render from colliding.
std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream);

}
