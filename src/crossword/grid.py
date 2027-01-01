"""Bounded crossword search. Coordinates can be negative until the board is centred."""

from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .models import Board, Candidate, Cell, Word


class NoLayout(ValueError):
    """The bounded search could not place eight distinct answers."""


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


type Priority = Callable[[Candidate, list[Candidate]], float]


def _layouts(
    pool: list[Candidate],
    seeds: list[Candidate],
    priority: Priority,
    per_seed_budget: int,
    global_budget: int,
    interleave: bool,
) -> Iterator[list[Placement]]:
    """Resume each seed's bounded DFS in turn to avoid exhausting one layout family."""
    index: dict[str, list[tuple[Candidate, int]]] = defaultdict(list)
    for item in pool:
        for i, ch in enumerate(item.answer):
            index[ch].append((item, i))
    nodes = 0

    def search(layout: list[Placement], visits: list[int]) -> Iterator[list[Placement]]:
        nonlocal nodes
        if len(layout) == 8:
            yield layout
            return
        if nodes >= global_budget or visits[0] >= per_seed_budget:
            return
        visits[0] += 1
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
            if nodes >= global_budget or visits[0] >= per_seed_budget:
                break
            yield from search([*layout, option], visits)

    searches = deque(
        search([Placement(seed, tuple((0, i) for i in range(len(seed.answer))))], [0])
        for seed in seeds
    )
    while searches and nodes < global_budget:
        branch = searches.popleft()
        layout = next(branch, None)
        if layout is not None:
            yield layout
            if interleave:
                searches.append(branch)


def solve(
    pool: list[Candidate], clues: dict[str, str], priority: Priority, budget: int = 3500
) -> Board:
    """Single-result search used by the original offline demo and as a fallback."""
    seeds = sorted(pool, key=lambda item: -(priority(item, []) + 0.08 * len(item.answer)))
    layout = next(_layouts(pool, seeds, priority, 150, budget, False), None)
    if not layout:
        raise NoLayout("No connected eight-word layout within search budget.")
    return render(layout, clues)


def solve_many(
    candidates: list[Candidate],
    max_boards: int = 40,
    per_seed_budget: int = 100,
    global_budget: int = 4500,
) -> list[Board]:
    """Collect distinct layouts. Clues are placeholders until tier optimization."""
    if min(max_boards, per_seed_budget, global_budget) < 1:
        raise ValueError("Board and search budgets must be positive")
    groups: dict[tuple[str, bool], deque[Candidate]] = defaultdict(deque)
    clues = {c.answer: c.direct for c in candidates}
    if len(clues) < 8:
        raise NoLayout("No connected eight-word layout with fewer than eight answers")
    for candidate in candidates:
        groups[candidate.article.topic, candidate.headline].append(candidate)
    seeds: list[Candidate] = []
    while any(groups.values()):
        seeds.extend(group.popleft() for group in groups.values() if group)

    # Vary the preferred headline mix across seeds. No learned parameters here.
    targets = {s.answer: (0.25, 0.5, 0.75)[i % 3] for i, s in enumerate(seeds)}
    headline = {c.answer: c.headline for c in candidates}

    def priority(item: Candidate, chosen: list[Candidate]) -> float:
        used = sum(c.article.topic == item.article.topic for c in chosen)
        repeated = any(c.article.source.url == item.article.source.url for c in chosen)
        target = targets[chosen[0].answer] if chosen else 0.5
        gap = target * (len(chosen) + 1) - sum(headline[c.answer] for c in chosen)
        # Keep the bounded search supplied with balanced layouts, even at extreme
        # headline targets. Sparse pools can still use a fourth word from a topic.
        balance = 1.5 * ((used < 2) - (used >= 3)) if item.article.topic != "other" else -3.0
        return (
            balance
            - 0.45 * used
            - repeated
            + (gap - 0.5) * (1 if headline[item.answer] else -1)
        )

    boards: dict[tuple[str, ...], Board] = {}
    for layout in _layouts(candidates, seeds, priority, per_seed_budget, global_budget, True):
        board = render(layout, clues)
        boards.setdefault(tuple(board.grid), board)
        if len(boards) >= max_boards:
            return list(boards.values())

    # A different seed ordering and the original 150-node allowance can rescue sparse pools.
    try:
        fallback = solve(candidates, clues, lambda item, chosen: 0.0)
    except ValueError:
        if not boards:
            raise
    else:
        boards.setdefault(tuple(fallback.grid), fallback)
    return list(boards.values())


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
