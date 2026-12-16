"""Prefix autocomplete trie and identifier tokenization helpers."""

from __future__ import annotations

import re


class AutocompleteTrie:
    """Prefix tree storing ranked search completions with top-k traversal."""

    def __init__(self) -> None:
        self._children: dict[str, dict] = {}

    def insert(self, term: str, weight: int = 1) -> None:
        """Register term with popularity score for prefix suggestions."""
        node = self._children
        for ch in term.lower():
            node = node.setdefault(ch, {})
        node["$"] = node.get("$", 0) + weight

    def suggest(self, prefix: str, limit: int = 5) -> list[tuple[str, int]]:
        """Collect up to limit terms starting with prefix ranked by weight."""
        node = self._children
        for ch in prefix.lower():
            if ch not in node:
                return []
            node = node[ch]

        matches: list[tuple[str, int]] = []

        def dfs(curr: dict, path: str) -> None:
            if "$" in curr:
                matches.append((path, int(curr["$"])))
            for k, nxt in curr.items():
                if k != "$":
                    dfs(nxt, path + k)

        dfs(node, prefix.lower())
        matches.sort(key=lambda item: item[1], reverse=True)
        return matches[:limit]


def split_identifier_subtokens(identifier: str) -> list[str]:
    """Break camelCase, PascalCase, and snake_case symbols into normalized keywords."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", identifier)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [tok.lower() for tok in re.split(r"[^A-Za-z0-9]+", spaced) if tok]
