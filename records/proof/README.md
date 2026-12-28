# The maximum score in NMBR 9 is 262

With two copies of each digit and free choice of the draw order, a player
can score **262** and reach **level 6**, counting the table as level 0.
The [replay](../free-order-262.txt) attains both maxima.
[The diagrams](NMBR9-262.pdf) show the seven levels on a common grid.

This is a computer-assisted proof for the best possible deal. The same
upper bound holds for every shuffle. A player facing a particular shuffle
may have to settle for less.

## Reproduce the result

Run from the repository root. The replay check needs only Python 3.
The full search also needs a C++17 compiler with GCC or Clang built-ins.

```sh
python3 records/check_play.py records/free-order-262.txt
python3 records/proof/check.py --smoke
python3 records/proof/check.py
```

The smoke test builds the programs, checks the tile grids against
[the independent checker](../check_play.py), and tests a legal 262-point
assignment and an impossible 293-point assignment. The full run also
regenerates every candidate above 262 in a temporary directory and tries
to build each one. It can take several minutes. Select a compiler with
`CXX`. For parallel search with an OpenMP-enabled compiler, run

```sh
OMP_NUM_THREADS=4 python3 records/proof/check.py --openmp
```

## Lower bound

The move order in the replay gives the following score.

| Level | Digits in play order | Area | Points |
|---:|:---|---:|---:|
| 0 | 0, 2, 4, 6, 0 | 46 | 0 |
| 1 | 4, 2, 6, 3 | 35 | 15 |
| 2 | 5, 5, 1 | 25 | 22 |
| 3 | 3, 9, 1 | 24 | 39 |
| 4 | 8, 9 | 18 | 68 |
| 5 | 7, 7 | 14 | 70 |
| 6 | 8 | 8 | 48 |
| **Total** | **20 tiles** | **170** | **262** |

## Upper bound

A *profile* lists the multiset of digits on every level, top first.
For example, the replay gives `262 8 77 89 139 155 2346 00246`.
The first number is the score. Each following group lists the digits on
one level. The leading zeros matter.

The first program generates a superset of all profiles scoring at least
263. The second checks the full geometry of each of them.

### 1. Work with finished towers

Each level must consist of disjoint tiles whose edge-contact graph is
connected. Each tile above the table must lie wholly on the preceding
level and intersect at least two distinct tiles there. The tiles can be
rotated but cannot be reflected.

Those conditions also suffice for some draw order. Build the tower from
the table up. Within each level, take a spanning tree of the contact graph,
choose a root and place each parent before its children. Every tile after
the first then shares an edge with a tile already down.

A tower of highest level $h$ needs at least $2h+1$ tiles because each
level below the top needs at least two. With 20 tiles, $h \le 9$.

### 2. Enumerate the upper levels exactly

[profiles.cpp](profiles.cpp) scans upward from the table conceptually.
Split the tower at the first level with at most three tiles. All levels
below the split have at least four. If there is no such split, put the
entire tower in the lower part.

Every connected graph on at most three vertices has a vertex adjacent
to all the others. Translate and rotate the tower so this central tile
has its bounding-box origin at (4, 4) and is unrotated. Every tile fits
within a 4 × 4 square. A tile touching the central tile can extend at most
four cells past it in any direction. The entire split level therefore
fits in a 12 × 12 window. Full support puts every higher level inside
that same window. The levels below the split have no such restriction.

The search tries every central digit and all nonoverlapping choices of
up to two neighbors. To move up one level, it lists all placements inside
the current footprint that cross at least one boundary between supporting
tiles. It takes all disjoint subsets respecting the inventory, recursing
upward from every connected nonempty subset. Even a disconnected partial
subset is extended, since a later tile can join its components.

The search can stop at every level. Two arrangements with the same profile
give identical inputs to the lower-level calculation below, so that
calculation runs once per profile. Both arrangements still get their own
geometric search upward. No step assumes that the number of tiles decreases
going up. The smallest five tiles have total area 32, so they cannot fit
on a three-tile footprint of at most 30 squares.

### 3. Relax the geometry below the split

For the remaining levels, keep the actual inventory, the minimum of four
tiles per level and the rule that area cannot increase going up. Dropping
the other geometric constraints can only increase the best possible score.

Write $A(X)$ for area and $V(X)$ for digit sum, both counting multiplicity.
Let $F(R,k,a)$ be the best relaxed score from assigning the remaining
multiset $R$ to levels 0 through $k-1$, requiring area at least $a$ at
the top. Choose the highest group $X$ first.

$$
F(R,k,a) =
\max_{\substack{X \subseteq R,\ |X| \ge 4 \\ a \le A(X),\ k A(X) \le A(R)}}
\left[(k-1)V(X)+F(R \setminus X,k-1,A(X))\right].
$$

The area test holds because all $k$ levels must cover at least $A(X)$
squares each. For $k=1$ the remainder goes on the table and scores zero
if it meets the size and area requirements. For $k=0$ the remainder must
be empty. Infeasible choices are discarded. The search caches the answer
by inventory, level count and area requirement. Each digit has zero, one
or two copies left, so there are only $3^{10}$ inventories.

If the upper part $U$ scores $S$ starting at relative level zero, its score
above $k$ lower levels is $S+kV(U)$. Add $F(R,k,a)$ with $a$ equal to the
split level's area, or zero for an empty upper part. A second traversal
keeps every lower assignment that can reach 263, including assignments
below the relaxed optimum.

| Highest level | Relaxed maximum | Profiles scoring at least 263 |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 68 | 0 |
| 2 | 128 | 0 |
| 3 | 193 | 0 |
| 4 | 253 | 0 |
| 5 | 276 | 2,171 |
| 6 | 293 | 108,432 |
| 7–9 | Infeasible | 0 |

This already proves that level 6 is the highest reachable level.

### 4. Check each profile from the top down

[realize.cpp](realize.cpp) starts afresh for each profile. It fixes one
top tile by translation and rotation and tries every connected arrangement
of the remaining top tiles. To construct the next level down, pick the
first upper square that still lacks support. Some lower tile must cover
that square. Try every remaining digit for that level, every rotation and
every way to align a cell of the tile with the selected square.

Reject same-level overlaps and placements containing a whole upper tile.
The latter would prevent that tile from ever having two supports. The
area difference between levels is the exact budget of lower cells outside
the upper footprint. Each placement consumes its own outside cells from
that budget. When one tile remains, it must cover all outstanding squares.

Once the footprint is covered, the chosen supports are connected. Each
intersects the connected upper footprint, which they cover together.
Any extra tiles can therefore be attached in some connected order by
the spanning-tree argument. The search tries all such extensions before
descending. On the ground, unused tiles can always attach outward at an
extreme edge.

The program translates the current level before working downward.
A connected group of $n$ tiles spans at most $4n$ in each dimension.
Every candidate here has at most five tiles per level. From a normalized
origin of (5, 5), the upper cells lie in coordinates 5 through 24, and
a tile covering one can extend at most three cells farther. Extra tiles
are attached after normalizing to (6, 6). All these local operations fit
in the program's 64 × 64 array without limiting the global board size.

### Reference run

The first program generated 110,603 distinct profiles. The SHA-256 of
its output with LF line endings is
`70a4f43aa6b4844ff32298561b71c58d14cefd3918ea0306eb13bee01e43d1c3`.
The driver checks the count and digest before starting the second pass.
The digest detects changes to the run. Completeness follows from the
enumeration above.

```text
Profiles checked 110603
Search nodes 1224722296
Realizable profiles 0
```

The second pass has no time limit or random choices. Since none of the
profiles works, every legal play scores at most 262. The replay attains
that bound.

## Background

The [publisher's rules](https://abacusspiele.de/wp-content/uploads/2021/01/NMBR9_Regel_GB.pdf)
specify the placements and scoring. Lagerkvist calls this free-order
problem F-9-2-20 in [Nmbr9 as a Constraint Programming Challenge](https://zayenz.se/papers/Lagerkvist_CP_Abstract_2019.pdf).
The [earlier bound of 354](../bound/upper_bound.py) uses an integer
program with geometric constraints on small levels.
