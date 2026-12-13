#pragma once
#include <string>
#include <vector>

// Rows of occupied cells in rotation zero, indexed by digit. Matches
// records/check_play.py and rust/src/piece.rs. Rotations never mirror a tile.
inline const std::vector<std::string> tile_grids[10] = {
    {"111", "101", "101", "111"},
    {"11", "01", "01", "01"},
    {"011", "011", "110", "111"},
    {"111", "001", "011", "111"},
    {"011", "010", "111", "011"},
    {"111", "111", "001", "111"},
    {"110", "100", "111", "111"},
    {"111", "010", "110", "100"},
    {"011", "011", "110", "110"},
    {"111", "111", "110", "110"},
};
