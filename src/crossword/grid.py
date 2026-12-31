"""Bounded crossword search. Coordinates can be negative until the board is centred."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from .models import Board, Candidate, Cell, Word


@dataclass(frozen=True)
class Placement:
    item: Candidate
    cells: tuple[Cell, ...]

    @property
    def down(self) -> bool:
        return self.cells[0][1] == self.cells[1][1]


def fits(
    cells: tuple[Cell, ...], occupied: dict[Cell, str], answer: str, dr: int, dc: int
) -> bool:
    r, c = cells[0]
    y, x = cells[-1]
    if (r - dr, c - dc) in occupied or (y + dr, x + dc) in occupied:
        return False
    for (r, c), ch in zip(cells, answer, strict=True):
        if (r, c) in occupied:
            if occupied[r, c] != ch:
                return False
        elif (r + dc, c + dr) in occupied or (r - dc, c - dr) in occupied:
            return False
    return True


def render(layout: list[Placement], clues: dict[str, str]) -> Board:
    grid = [["#"] * 9 for _ in range(9)]
    rows, cols = zip(*(p for entry in layout for p in entry.cells), strict=True)
    dy = (8 - max(rows) - min(rows)) // 2
    dx = (8 - max(cols) - min(cols)) // 2
    starts = sorted({entry.cells[0] for entry in layout})
    words = []
    for entry in sorted(layout, key=lambda e: (e.cells[0], e.down)):
        item = entry.item
        for (r, c), ch in zip(entry.cells, item.answer, strict=True):
            grid[r + dy][c + dx] = ch
        r, c = entry.cells[0]
        num = starts.index((r, c)) + 1
        words.append(
            Word(
                id=f"{num}{'D' if entry.down else 'A'}",
                direction="down" if entry.down else "across",
                row=r + dy + 1,
                col=c + dx + 1,
                answer=item.answer,
                clue=clues[item.answer],
                source=item.article.source,
                topic=item.article.topic,
            )
        )
    result = Board(grid=["".join(row) for row in grid], words=words)
    validate_board(result)
    return result


def solve(
    pool: list[Candidate],
    clues: dict[str, str],
    priority: Callable[[Candidate, list[Candidate]], float],
    budget: int = 3500,
) -> Board:
    """Index potential intersections by letter and try the highest-ranked fits first."""
    index: dict[str, list[tuple[Candidate, int]]] = defaultdict(list)
    for item in pool:
        for i, ch in enumerate(item.answer):
            index[ch].append((item, i))
    nodes = 0

    def search(layout: list[Placement], limit: int) -> list[Placement] | None:
        nonlocal nodes
        if len(layout) == 8:
            return layout
        if nodes >= limit:
            return None
        nodes += 1
        chosen = [p.item for p in layout]
        used = {item.answer for item in chosen}
        occupied: dict[Cell, str] = {}
        axes: dict[Cell, set[bool]] = defaultdict(set)
        for entry in layout:
            for pos, ch in zip(entry.cells, entry.item.answer, strict=True):
                occupied[pos] = ch
                axes[pos].add(entry.down)
        rows, cols = zip(*occupied, strict=True)
        lo, hi, left, right = min(rows), max(rows), min(cols), max(cols)
        options = []
        seen = set()
        for (r, c), ch in occupied.items():
            if len(axes[r, c]) != 1:
                continue
            dr, dc = (1, 0) if False in axes[r, c] else (0, 1)
            for item, i in index[ch]:
                if item.answer in used:
                    continue
                y, x = r - i * dr, c - i * dc
                key = (item.answer, y, x, dr)
                if key in seen:
                    continue
                seen.add(key)
                n = len(item.answer)
                if (
                    y < hi - 8
                    or x < right - 8
                    or y + dr * (n - 1) > lo + 8
                    or x + dc * (n - 1) > left + 8
                ):
                    continue
                cells = tuple((y + j * dr, x + j * dc) for j in range(n))
                if any(bool(dr) in axes.get(pos, ()) for pos in cells):
                    continue
                if fits(cells, occupied, item.answer, dr, dc):
                    crossings = sum(pos in occupied for pos in cells)
                    score = priority(item, chosen) + 0.35 * crossings
                    options.append((score, Placement(item, cells)))
        for _, option in sorted(options, key=lambda pair: -pair[0]):
            if nodes >= limit:
                break
            found = search([*layout, option], limit)
            if found:
                return found
        return None

    seeds = sorted(pool, key=lambda item: -(priority(item, []) + 0.08 * len(item.answer)))
    for seed in seeds:
        if nodes >= budget:
            break
        start = Placement(seed, tuple((0, i) for i in range(len(seed.answer))))
        result = search([start], min(nodes + 150, budget))
        if result:
            return render(result, clues)
    raise ValueError(f"No connected eight-word layout in {nodes} nodes. Try a larger pool.")


def validate_board(board: Board) -> None:
    """Reconstruct the numbered runs independently of the placement algorithm."""
    filled = {
        (r, c): ch for r, row in enumerate(board.grid) for c, ch in enumerate(row) if ch != "#"
    }
    if not filled:
        raise ValueError("Empty grid")
    reached = set()
    todo = [next(iter(filled))]
    while todo:
        r, c = todo.pop()
        if (r, c) in reached:
            continue
        reached.add((r, c))
        todo.extend(
            p
            for p in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))
            if p in filled and p not in reached
        )
    if reached != filled.keys():
        raise ValueError("Disconnected grid")
    starts: dict[Cell, int] = {}
    runs = {}
    for r, c in filled:
        for dr, dc, suffix, direction in [(0, 1, "A", "across"), (1, 0, "D", "down")]:
            if (r - dr, c - dc) in filled or (r + dr, c + dc) not in filled:
                continue
            num = starts.setdefault((r, c), len(starts) + 1)
            word = ""
            while (pos := (r + dr * len(word), c + dc * len(word))) in filled:
                word += filled[pos]
            runs[f"{num}{suffix}"] = (direction, r + 1, c + 1, word)
    declared = {w.id: (w.direction, w.row, w.col, w.answer) for w in board.words}
    if len(declared) != 8 or len({w.answer for w in board.words}) != 8 or runs != declared:
        raise ValueError("Declared words do not match the eight numbered grid runs")
