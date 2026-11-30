"""Path decompositions for the Dependency-Conflict Graph.

The journal paper assumes a nice path decomposition is supplied. Width
computation is NP-hard. This module validates a supplied decomposition,
turns a valid path decomposition into a nice one, and searches for a
minimum-width decomposition only on tiny graphs. It does not invent a width
when neither a supplied decomposition nor a completed search is available.
"""

from __future__ import annotations

from itertools import permutations
from typing import Iterable, Optional


EXACT_LAYOUT_MAX_VERTICES = 9


def undirected_edge(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left <= right else (right, left)


def validate_path_decomposition(
    vertices: Iterable[str],
    edges: Iterable[tuple[str, str]],
    bags: list[list[str]],
) -> Optional[str]:
    """Return an error string when bags are not a path decomposition."""
    names = [str(vertex) for vertex in vertices]
    present = set(names)
    if len(present) != len(names):
        return "Duplicate vertex ids."
    if any(len(bag) != len(set(bag)) for bag in bags):
        return "A bag contains a repeated vertex."
    unknown = sorted({vertex for bag in bags for vertex in bag if vertex not in present})
    if unknown:
        return f"Bag contains vertices outside the instance: {unknown}."
    covered = {vertex for bag in bags for vertex in covered_vertices(bag)}
    missing = sorted(present - covered)
    if missing:
        return f"Vertices missing from every bag: {missing}."
    for left, right in edges:
        pair = undirected_edge(str(left), str(right))
        if pair[0] not in present or pair[1] not in present:
            return f"Edge {pair} is outside the vertex set."
        if not any(pair[0] in bag and pair[1] in bag for bag in bags):
            return f"Edge {pair} is not covered by any bag."
    index_of = {vertex: [] for vertex in present}
    for index, bag in enumerate(bags):
        for vertex in bag:
            index_of[vertex].append(index)
    for vertex, indexes in index_of.items():
        if not indexes:
            continue
        if indexes[-1] - indexes[0] + 1 != len(indexes):
            return f"Vertex {vertex} does not appear in a contiguous sequence of bags."
    return None


def covered_vertices(bag: Iterable[str]) -> set[str]:
    return {str(vertex) for vertex in bag}


def decomposition_width(bags: list[list[str]]) -> int:
    if not bags:
        return 0
    return max(len(set(bag)) for bag in bags) - 1


def nice_path_decomposition(bags: list[list[str]]) -> list[dict[str, object]]:
    """Turn a valid path decomposition into a nice one of the same width.

    The construction follows the standard linear-time nicification used by
    Cygan et al. and assumed by the paper: an empty leaf, then one introduce
    or forget bag per vertex change. Join bags are not created.
    """
    steps: list[dict[str, object]] = [{"kind": "leaf", "vertices": (), "vertex": None}]
    current: list[str] = []
    for bag in bags:
        target = list(dict.fromkeys(str(vertex) for vertex in bag))
        target_set = set(target)
        for vertex in list(current):
            if vertex not in target_set:
                current.remove(vertex)
                steps.append({"kind": "forget", "vertices": tuple(current), "vertex": vertex})
        for vertex in target:
            if vertex not in current:
                current.append(vertex)
                steps.append({"kind": "introduce", "vertices": tuple(current), "vertex": vertex})
    return steps


def bags_from_vertex_separation(order: list[str], neighbors: dict[str, set[str]]) -> list[list[str]]:
    """Bags B_i = {v_i} plus earlier vertices that still have a later neighbor.

    A vertex stays through bag i exactly when its latest neighbor is at
    position i or later. That latest position is fixed for one order, so each
    vertex's neighborhood is scanned once rather than once per later bag.
    """
    position = {vertex: index for index, vertex in enumerate(order)}
    rightmost = {}
    for vertex in order:
        furthest = -1
        for neighbor in neighbors.get(vertex, ()):
            place = position[neighbor]
            if place > furthest:
                furthest = place
        rightmost[vertex] = furthest
    bags = []
    for index, vertex in enumerate(order):
        bag = [vertex]
        for earlier in order[:index]:
            if rightmost[earlier] >= index:
                bag.append(earlier)
        bags.append(bag)
    return bags


def minimum_path_decomposition(
    vertices: list[str],
    edges: list[tuple[str, str]],
) -> Optional[dict[str, object]]:
    """Exact minimum-width path decomposition by vertex-separation search.

    Returns None when the graph is larger than the search limit. That is an
    unsupported decomposition, not an estimated width.
    """
    names = list(dict.fromkeys(vertices))
    if len(names) > EXACT_LAYOUT_MAX_VERTICES:
        return None
    neighbors: dict[str, set[str]] = {vertex: set() for vertex in names}
    for left, right in edges:
        if left == right:
            continue
        neighbors[left].add(right)
        neighbors[right].add(left)
    if not names:
        return {"bags": [], "width": 0, "minimum_width": True, "method": "empty"}
    # Adjacency is immutable for this search. Orders only change positions.
    index_of = {name: index for index, name in enumerate(names)}
    adjacency = [tuple(index_of[neighbor] for neighbor in neighbors[name]) for name in names]
    count = len(names)
    position = [0] * count
    rightmost = [-1] * count
    best_width = None
    best_order: Optional[tuple[int, ...]] = None
    for order in permutations(range(count)):
        for place, vertex in enumerate(order):
            position[vertex] = place
        for vertex, adjacent in enumerate(adjacency):
            furthest = -1
            for neighbor in adjacent:
                place = position[neighbor]
                if place > furthest:
                    furthest = place
            rightmost[vertex] = furthest
        width = 0
        too_wide = False
        for index in range(count):
            size = 1
            for earlier_place in range(index):
                if rightmost[order[earlier_place]] >= index:
                    size += 1
            bag_width = size - 1
            if bag_width > width:
                width = bag_width
            if best_width is not None and width >= best_width:
                too_wide = True
                break
        if too_wide:
            continue
        if best_width is None or width < best_width:
            best_width = width
            best_order = order
            if width == 0:
                break
    winning = [names[index] for index in best_order]  # type: ignore[union-attr]
    return {
        "bags": bags_from_vertex_separation(winning, neighbors),
        "width": int(best_width or 0),
        "minimum_width": True,
        "method": "vertex_separation_search",
    }


def path_union_decomposition(
    vertices: list[str],
    edges: list[tuple[str, str]],
) -> Optional[dict[str, object]]:
    """Valid width-at-most-1 decomposition when every component is a path.

    A cycle or a vertex of degree greater than 2 returns None. The width is
    the width of this decomposition. It is minimum for a disjoint union of
    paths, which is recorded separately from a general pathwidth claim.
    """
    names = list(dict.fromkeys(vertices))
    neighbors: dict[str, set[str]] = {vertex: set() for vertex in names}
    for left, right in edges:
        if left == right or left not in neighbors or right not in neighbors:
            return None
        if right in neighbors[left]:
            continue
        neighbors[left].add(right)
        neighbors[right].add(left)
    if any(len(adjacent) > 2 for adjacent in neighbors.values()):
        return None
    seen: set[str] = set()
    bags: list[list[str]] = []
    for start in names:
        if start in seen or neighbors[start]:
            continue
        seen.add(start)
        bags.append([start])
    for start in names:
        if start in seen or len(neighbors[start]) == 2:
            continue
        path = [start]
        seen.add(start)
        previous = None
        current = start
        while True:
            nxt = [item for item in neighbors[current] if item != previous]
            if not nxt:
                break
            if len(nxt) != 1 or nxt[0] in seen:
                return None
            previous, current = current, nxt[0]
            seen.add(current)
            path.append(current)
        for index in range(len(path) - 1):
            bags.append([path[index], path[index + 1]])
        if len(path) == 1:
            bags.append(path)
    if len(seen) != len(names):
        return None
    width = decomposition_width(bags)
    return {
        "bags": bags,
        "width": width,
        "minimum_width": True,
        "method": "disjoint_paths",
    }
