// Given the top-to-bottom profiles emitted by profiles.cpp, try every
// way to realize each. A successful run with zero survivors yields the
// upper bound when the list of profiles is exhaustive.
// ./realize < candidates.txt
#include "tiles.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace exact {
using namespace std;
using U = uint64_t;
const int area[] = {10, 5, 9, 9, 8, 10, 9, 7, 8, 10};
struct Shape {
    int v, xs, ys;
    array<int, 4> row;
};
vector<Shape> shapes;
// For each tile digit, collect every rotation and every alignment covering
// the target cell (0,0). All such placements fit a 7x7 window, packed into
// seven bytes with its central bit at offset 3*8+3.
struct Offset {
    int id, dx, dy;
    U mask;
};
vector<Offset> touches[10];
void piece(int v, int xs, int ys, array<int, 4> row) {
    int id = shapes.size();
    shapes.push_back({v, xs, ys, row});
    for (int y = 0; y < ys; y++)
        for (int x = 0; x < xs; x++)
            if (row[y] >> x & 1) {
                U mask = 0;
                for (int i = 0; i < ys; i++)
                    mask |= U(row[i]) << (8 * (i + 3 - y) + 3 - x);
                touches[v].push_back({id, -x, -y, mask});
            }
}
struct Pl {
    int id, x, y;
};
// Connected n-tile layouts span at most 4n in each direction. Each level is
// normalized before use, with top and left margins of 5 or 6 cells. With
// n <= 12 even the temporary 3-cell overhangs fit in the 64x64 board.
struct Board {
    U row[64] = {};
    Pl list[14];
    int size = 0;
    inline void add(int id, int x, int y) {
        assert(size < 12 && x >= 0 && y >= 0 && x + shapes[id].xs <= 64 && y + 4 <= 64);
        list[size++] = {id, x, y};
        auto r = shapes[id].row;
        for (int i = 0; i < 4; i++)
            row[y + i] |= U(r[i]) << x;
    }
    inline void undo() {
        auto [id, x, y] = list[--size];
        auto r = shapes[id].row;
        for (int i = 0; i < 4; i++)
            row[y + i] ^= U(r[i]) << x;
    }
    inline U window(int x, int y) const {
        assert(x >= 3 && x <= 60 && y >= 3 && y <= 60);
        U mask = 0;
        for (int i = 0; i < 7; i++)
            mask |= ((row[y + i - 3] >> (x - 3)) & 127) << (8 * i);
        return mask;
    }
    // A supporting tile may not fully contain any single upper tile.
    inline bool single(int id, int x, int y, int cov) const {
        for (int j = 0; j < size; j++) {
            auto [t, a, b] = list[j];
            auto &s = shapes[t];
            if (area[s.v] > cov || a < x || b < y || a + s.xs > x + shapes[id].xs ||
                b + s.ys > y + shapes[id].ys)
                continue;
            int i = 0;
            for (; i < s.ys; i++)
                if ((s.row[i] << (a - x)) & ~shapes[id].row[i + b - y])
                    break;
            if (i == s.ys)
                return true;
        }
        return false;
    }
};
struct Solver {
    uint64_t visited = 0;
    vector<string> digits;
    int n;
    Board obs[12];
    int counts[12][10] = {}, ar[12] = {};
    explicit Solver(vector<string> d) : digits(d), n(d.size()) {
        for (int l = 0; l < n; l++)
            for (char c : d[l]) {
                int v = c - '0';
                counts[l][v]++;
                ar[l] += area[v];
            }
    }
    // Level l is complete. Normalize it and search for a supporting level.
    bool layer(int l, Board &b) {
        if (l + 1 == n)
            return true;
        int x = 64, y = 64;
        for (int i = 0; i < b.size; i++) {
            auto p = b.list[i];
            x = min(p.x, x);
            y = min(p.y, y);
        }
        auto &upper = obs[l];
        while (upper.size)
            upper.undo();
        for (int i = 0; i < b.size; i++) {
            auto [id, a, c] = b.list[i];
            upper.add(id, a - x + 5, c - y + 5);
        }
        Board next;
        return cover(l + 1, next, ar[l + 1] - ar[l]);
    }
    // The supporting tiles intersecting the connected upper footprint form
    // a connected cluster. Add any remaining tiles in every connected order.
    // On the ground, arbitrary extras always fit, by attaching at an exposed
    // extreme edge. The same procedure builds the topmost layer from one tile.
    bool extend(int l, Board &b) {
        if (l + 1 == n)
            return true;
        if ((int)digits[l].size() == b.size)
            return layer(l, b);
        ++visited;
        int x = 64, y = 64;
        for (int i = 0; i < b.size; i++) {
            auto p = b.list[i];
            x = min(x, p.x);
            y = min(y, p.y);
        }
        Board norm;
        for (int i = 0; i < b.size; i++) {
            auto p = b.list[i];
            norm.add(p.id, p.x - x + 6, p.y - y + 6);
        }
        for (int id = 0; id < (int)shapes.size(); id++) {
            auto &s = shapes[id];
            int v = s.v;
            if (!counts[l][v])
                continue;
            for (int b0 = 2; b0 <= 6 + 4 * norm.size; b0++)
                for (int a = 2; a <= 6 + 4 * norm.size; a++) {
                    U adj = 0, collision = 0;
                    for (int i = 0; i < s.ys; i++) {
                        U bits = U(s.row[i]) << a;
                        collision |= bits & norm.row[b0 + i];
                        adj |= bits & (norm.row[b0 + i - 1] | norm.row[b0 + i + 1] |
                                       (norm.row[b0 + i] << 1) | (norm.row[b0 + i] >> 1));
                    }
                    if (collision || !adj)
                        continue;
                    norm.add(id, a, b0);
                    counts[l][v]--;
                    if (extend(l, norm))
                        return true;
                    norm.undo();
                    counts[l][v]++;
                }
        }
        return false;
    }
    // Cover the first still-uncovered upper square. The unused area is
    // fixed by the difference in area between the two levels. Deduct from
    // it exactly the number of cells of this tile outside the upper level.
    bool cover(int l, Board &b, int waste) {
        ++visited;
        const Board &up = obs[l - 1];
        int y = 5, end = 5 + up.size * 4;
        U rem = 0;
        for (; y < end; y++)
            if ((rem = up.row[y] & ~b.row[y]))
                break;
        if (!rem)
            return extend(l, b);
        if (b.size == int(digits[l].size()))
            return false;
        int x = __builtin_ctzll(rem);
        U occ = b.window(x, y), under = up.window(x, y);
        bool last = b.size + 1 == int(digits[l].size());
        if (last) {
            // No final support tile can span more than four rows.
            for (int j = y + 4; j < end; j++)
                if (up.row[j] & ~b.row[j])
                    return false;
        }
        // When only one tile remains it must contain all outstanding
        // upper squares within this window.
        U must = last ? (under & ~occ) : 0;
        for (int v = 0; v < 10; v++)
            if (counts[l][v]) {
                for (auto [id, dx, dy, mask] : touches[v]) {
                    if ((mask & occ) || (must & ~mask))
                        continue;
                    int unused = __builtin_popcountll(mask & ~under);
                    if (unused > waste || (last && unused != waste))
                        continue;
                    if (up.single(id, x + dx, y + dy, area[v] - unused))
                        continue;
                    b.add(id, x + dx, y + dy);
                    counts[l][v]--;
                    if (cover(l, b, waste - unused))
                        return true;
                    b.undo();
                    counts[l][v]++;
                }
            }
        return false;
    }
    // Rotation and translation of the complete tower can always fix one
    // chosen top tile in its original orientation.
    bool run() {
        Board base;
        for (int id = 0; id < (int)shapes.size(); id++)
            if (shapes[id].v == digits[0][0] - '0') {
                base.add(id, 6, 6);
                counts[0][digits[0][0] - '0']--;
                return extend(0, base);
            }
        abort();
    }
};
void init() {
    for (int v = 0; v < 10; v++) {
        auto g = tile_grids[v];
        do {
            int h = g.size(), w = g.front().size(), n = 0;
            array<int, 4> rows{};
            vector<string> rot(w, string(h, '0'));
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    rot[x][h - 1 - y] = g[y][x];
                    if (g[y][x] == '1') {
                        rows[y] |= 1 << x;
                        n++;
                    }
                }
            assert(area[v] == n);
            piece(v, w, h, rows);
            g = rot;
        } while (g != tile_grids[v]);
    }
}
} // namespace exact

int main() {
    using namespace std;
    using namespace exact;
    init();
    vector<vector<string>> profiles;
    string line;
    while (getline(cin, line)) {
        istringstream in(line);
        int score;
        if (!(in >> score))
            throw runtime_error("Missing score");
        string layer;
        vector<string> p;
        while (in >> layer) {
            if (layer.size() > 12 || layer.find_first_not_of("0123456789") != string::npos)
                throw runtime_error("Malformed or oversized level");
            p.push_back(layer);
        }
        if (p.empty() || p.size() > 10)
            throw runtime_error("Invalid level count");
        int occurrences[10] = {}, check = 0, prev = 0;
        for (int k = 0; k < int(p.size()); k++) {
            int a = 0;
            for (char d : p[k]) {
                occurrences[d - '0']++;
                check += (d - '0') * (int(p.size()) - 1 - k);
                a += area[d - '0'];
            }
            if (a < prev)
                throw runtime_error("Invalid area sequence");
            prev = a;
        }
        if (check != score ||
            !all_of(occurrences, occurrences + 10, [](int n) { return n == 2; }))
            throw runtime_error("Bad score or deck");
        profiles.push_back(p);
    }
    if (!cin.eof())
        throw runtime_error("Input read error");
    if (profiles.empty()) {
        cerr << "No profiles to check\n";
        return 2;
    }
    uint64_t nodes = 0, yes = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : nodes, yes)
#endif
    for (int i = 0; i < int(profiles.size()); i++) {
        Solver test(profiles[i]);
        if (test.run()) {
            yes++;
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                cout << "Realizable";
                for (auto &s : profiles[i])
                    cout << " " << s;
                cout << endl;
            }
        }
        nodes += test.visited;
    }
    cerr << "Profiles checked " << profiles.size() << "\nSearch nodes " << nodes
         << "\nRealizable profiles " << yes << "\n";
    return yes ? 1 : 0;
}
