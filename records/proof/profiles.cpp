// Exhaustive relaxation of the free-order NMBR 9 problem.
// Usage: ./profiles [threshold] > candidates.txt
// The score and height bounds do not depend on the output threshold.
#include "tiles.h"
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <iostream>
#include <set>
#include <string>
#include <vector>
using namespace std;
// A multiset is a base-3 integer. The d-th trit counts copies of d.
// With no more than two of anything, addition/subtraction has no carries.
const int N = 59049, full = N - 1;
int one[10], countTiles[N], area[N], value[N], twice[N], present[N];
string digits[N];
bool compatible(int a, int b) { return !((twice[a] & present[b]) | (present[a] & twice[b])); }
vector<int> subs[N];
void deck() {
    int unit = 1;
    for (int v = 0; v < 10; v++) {
        one[v] = unit;
        unit *= 3;
    }
    for (int s = 1; s < N; s++) {
        for (int d = 0; d < 10; d++)
            if (s / one[d] % 3) {
                int p = s - one[d];
                countTiles[s] = countTiles[p] + 1;
                area[s] = area[p];
                for (auto &row : tile_grids[d])
                    area[s] += count(row.begin(), row.end(), '1');
                value[s] = value[p] + d;
                present[s] = present[p] | (1 << d);
                twice[s] = twice[p] | (present[p] & (1 << d));
                digits[s] = char('0' + d) + digits[p];
                break;
            }
    }
}
// Any candidate for the top one of k >= 2 large levels has at least
// four tiles and consumes at most half the remaining area.
void sub(int s, int v, int m) {
    if (v == 10) {
        if (countTiles[m] >= 4 && 2 * area[m] <= area[s])
            subs[s].push_back(m);
        return;
    }
    for (int i = 0; i <= s / one[v] % 3; i++)
        sub(s, v + 1, m + i * one[v]);
}
const int BAD = -10000;
// Largest contribution from s in k levels numbered 0,...,k-1, each
// with at least four tiles. Area cannot increase going up, and the
// top of this section must provide at least "required" cells.
// There are 170 cells, so for k >= 2 the required area is at most 85.
short dp[6][N][86]; // score+1, or zero if unvisited
int below(int s, int k, int required) {
    if (k == 0)
        return s == 0 ? 0 : BAD;
    if (countTiles[s] < 4 * k || area[s] < k * required)
        return BAD;
    if (k == 1)
        return 0;
    assert(required <= 85);
    auto &r = dp[k][s][required];
    if (r)
        return r - 1;
    if (subs[s].empty())
        sub(s, 0, 0);
    int best = BAD;
    for (int x : subs[s])
        if (area[x] >= required && k * area[x] <= area[s]) {
            int rest = below(s - x, k - 1, area[x]);
            if (rest >= 0)
                best = max(best, (k - 1) * value[x] + rest);
        }
    r = 1 + best;
    return best;
}
using Bits = bitset<256>;
struct Tile {
    int code, row, col, h, w;
    Bits cells, edge;
    unsigned rows[4] = {};
};
vector<Tile> pool;
using Placed = const Tile *;
using Layer = vector<Placed>;
// Index each distinct rotated tile by the 4x4 occupancy patterns
// containing it at a given bounding-box origin.
vector<int> shapesFit[65536];
int pos[12][12][40];
Placed anchor[10];
void tiles() {
    pool.reserve(40 * 12 * 12); // Keeps the anchor pointers stable.
    int id = 0;
    for (int d = 0; d < 10; d++) {
        auto g = tile_grids[d];
        for (int r = 0; r < 4; r++) {
            int h = g.size(), w = g[0].size(), mask = 0;
            for (int i = 0; i < h; i++)
                for (int j = 0; j < w; j++)
                    if (g[i][j] == '1')
                        mask |= 1 << (4 * i + j);
            for (int a = mask;; a = (a + 1) | mask) {
                shapesFit[a].push_back(id);
                if (a == 65535)
                    break;
            }
            for (int y = 0; y + h <= 12; y++)
                for (int x = 0; x + w <= 12; x++) {
                    Tile t{one[d], y, x, h, w, {}, {}};
                    for (int i = 0; i < h; i++)
                        for (int j = 0; j < w; j++)
                            if (g[i][j] == '1') {
                                int p = (y + i + 1) * 16 + x + j + 1;
                                t.cells.set(p);
                                for (int delta : {-16, 16, -1, 1})
                                    t.edge.set(p + delta);
                                t.rows[i] |= 1u << (x + j);
                            }
                    pos[y][x][id] = pool.size();
                    pool.push_back(t);
                    if (r == 0 && y == 4 && x == 4)
                        anchor[d] = &pool.back();
                }
            vector<string> next(w, string(h, '0'));
            for (int i = 0; i < h; i++)
                for (int j = 0; j < w; j++)
                    next[j][h - 1 - i] = g[i][j];
            if (next == tile_grids[d])
                break;
            g = next;
            id++;
        }
        id++;
    }
}
bool connected(const Layer &l) {
    Bits edges = l[0]->edge;
    int included = 1;
    for (int i = 1; i < int(l.size()); i++) {
        bool added = false;
        for (int j = 1; j < int(l.size()); j++)
            if (!(included >> j & 1) && (l[j]->cells & edges).any()) {
                included |= 1 << j;
                edges |= l[j]->edge;
                added = true;
                break;
            }
        if (!added)
            return false;
    }
    return true;
}
// top contains the exact section, starting with the lowest level
// having <=3 tiles. Deduplicate only for evaluating the relaxation,
// never for further geometric expansion.
int best[10];
vector<int> top;
int threshold = 263;
long long emitted = 0;
set<vector<int>> evaluated;
bool pairsSeen[1000][1000];
int indexSmall[N];

// Recursively emit every completion that might reach the threshold.
void emit(int s, int k, int req, int score, const string &start) {
    if (k <= 1) {
        assert(score >= threshold);
        cout << score << start;
        if (k)
            cout << " " << digits[s];
        cout << "\n";
        ++emitted;
        return;
    }
    for (int x : subs[s])
        if (area[x] >= req && k * area[x] <= area[s]) {
            int next = score + (k - 1) * value[x];
            if (next + below(s - x, k - 1, area[x]) >= threshold)
                emit(s - x, k - 1, area[x], next, start + " " + digits[x]);
        }
}
void consider(int used, int score) {
    if (top.size() <= 2) {
        int a = top.empty() ? 0 : indexSmall[top[0]], b = top.size() < 2 ? 0 : indexSmall[top[1]];
        if (pairsSeen[a][b])
            return;
        pairsSeen[a][b] = true;
    } else if (!evaluated.insert(top).second)
        return;
    int rem = full - used;
    int req = top.empty() ? 0 : area[top[0]];
    for (int k = countTiles[rem] / 4; k >= 0; k--) {
        int extra = below(rem, k, req);
        if (extra < 0)
            continue;
        int h = k + int(top.size()) - 1;
        assert(h >= 0 && h < 10);
        int a = score + k * value[used];
        best[h] = max(best[h], a + extra);
        if (a + extra >= threshold) {
            string p;
            for (auto it = top.rbegin(); it != top.rend(); it++)
                p += " " + digits[*it];
            emit(rem, k, req, a, p);
        }
    }
}
// Include every connected, non-overlapping subset of upper placements.
// Recurse even on disconnected partial subsets. Later tiles can join them.
void climb(const Layer &l, int used, int score);
void pack(const Layer &options, int start, Bits occupied, Layer &nextL, int used, int score,
          int group) {
    for (int i = start; i < int(options.size()); i++) {
        Placed t = options[i];
        if ((occupied & t->cells).any() || !compatible(used, t->code))
            continue;
        nextL.push_back(t);
        if (connected(nextL)) {
            top.push_back(group + t->code);
            climb(nextL, used + t->code, score + value[group + t->code] * (int(top.size()) - 1));
            top.pop_back();
        }
        pack(options, i + 1, occupied | t->cells, nextL, used + t->code, score, group + t->code);
        nextL.pop_back();
    }
}
void climb(const Layer &l, int used, int score) {
    consider(used, score);
    if (l.size() == 1 || used == full)
        return;
    // The next level lies within this one. Its tiles each have a
    // tight bounding box of at least 2 by 2 and at most 4 by 4.
    unsigned rows[16] = {};
    int r0 = 12, c0 = 12, r1 = 0, c1 = 0;
    for (auto t : l) {
        r0 = min(r0, t->row);
        c0 = min(c0, t->col);
        r1 = max(r1, t->row + t->h);
        c1 = max(c1, t->col + t->w);
        for (int i = 0; i < t->h; i++)
            rows[t->row + i] |= t->rows[i];
    }
    Layer options;
    for (int i = r0; i <= r1 - 2; i++)
        for (int j = c0; j <= c1 - 2; j++) {
            int mask = 0;
            for (int a = 0; a < 4; a++)
                mask |= ((rows[i + a] >> j) & 15) << (4 * a);
            for (int id : shapesFit[mask]) {
                auto p = &pool[pos[i][j][id]];
                if (!compatible(used, p->code))
                    continue;
                // A candidate fully inside any single support tile is illegal.
                bool ok = true;
                for (auto t : l)
                    if ((p->cells & ~t->cells).none()) {
                        ok = false;
                        break;
                    }
                if (ok)
                    options.push_back(p);
            }
        }
    Layer nextL;
    pack(options, 0, {}, nextL, used, score, 0);
}
int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    if (argc > 1)
        threshold = stoi(argv[1]);
    if (argc > 2 || threshold < 1) {
        cerr << "Usage: profiles [minimum_score]\n";
        return 2;
    }
    fill(begin(best), end(best), -1);
    deck();
    tiles();
    int m = 0;
    // The five smallest tiles have total area 32, exceeding the
    // largest three-tile footprint (30). All exact levels have <=4 tiles.
    for (int s = 0; s < N; s++) {
        if (countTiles[s] <= 4)
            indexSmall[s] = m++;
        else
            assert(area[s] > 30);
    }
    assert(m <= 1000 && area[full] == 170);
    consider(0, 0); // no level of at most three tiles

    // Each connected set of <=3 tiles has a tile touching every other
    // tile. Fix that tile at (4,4) in rotation zero. Any touching tile
    // extends by at most 4 cells to each side, so a 12x12 grid suffices.
    // All higher levels stay inside that grid. No restriction is placed
    // on the dimensions of lower levels.
    for (int v = 0; v < 10; v++) {
        auto t = anchor[v];
        Layer neigh;
        top = {one[v]};
        climb({t}, one[v], 0);
        for (auto &x : pool)
            if ((x.cells & t->cells).none() && (x.cells & t->edge).any()) {
                int two = t->code + x.code;
                top = {two};
                climb({t, &x}, two, 0);
                for (auto y : neigh)
                    if ((y->cells & x.cells).none() && compatible(two, y->code)) {
                        top = {two + y->code};
                        climb({t, &x, y}, top[0], 0);
                    }
                neigh.push_back(&x);
            }
    }
    for (int i = 0; i < 10; i++) {
        cerr << "Highest level " << i << "  ";
        if (best[i] < 0)
            cerr << "impossible";
        else
            cerr << best[i];
        cerr << "\n";
    }
    cerr << "Relaxed upper bound " << *max_element(begin(best), end(best)) << "\n";
    cerr << "Profiles at or above " << threshold << ": " << emitted << "\n";
    cout.flush();
    if (!cout)
        return 1;
}
