"""
TreeNode — Data structure for reasoning branches in the ToT tree.

Each node holds one reasoning step, a composite score, linkage to
its parent (for path reconstruction), and children (for tree traversal).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TreeNode:
    """A single node in the Tree-of-Thought reasoning tree.

    Attributes:
        node_id:         Unique identifier for this node.
        thought:         The reasoning step text at this node.
        depth:           Distance from the root (root = 0).
        parent:          Reference to the parent node (None for root).
        children:        List of child nodes expanded from this node.
        score:           Composite evaluation score in [0, 1].
        score_breakdown: Per-factor scores mapping factor name → value.
        is_terminal:     Whether this node represents a final-answer step.
        metadata:        Extensible dict for extra info (token count, timing, etc.)
    """

    thought: str
    depth: int = 0
    parent: Optional["TreeNode"] = None
    node_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    children: list["TreeNode"] = field(default_factory=list)
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)
    is_terminal: bool = False
    metadata: dict = field(default_factory=dict)

    # ── Path Reconstruction ────────────────────────────────────────────

    def get_reasoning_path(self) -> list[str]:
        """Walk from root to this node and return the list of thoughts.

        Returns:
            Ordered list of reasoning step strings, starting from the root.
        """
        path: list[str] = []
        node: Optional[TreeNode] = self
        while node is not None:
            path.append(node.thought)
            node = node.parent
        path.reverse()
        return path

    def get_full_context(self) -> str:
        """Concatenate the full reasoning path into a single string.

        Each step is prefixed with its step number for clarity.

        Returns:
            Formatted string of all reasoning steps from root to here.
        """
        steps = self.get_reasoning_path()
        # Skip the root node (which holds the problem statement)
        reasoning_steps = steps[1:] if len(steps) > 1 else steps
        numbered = [
            f"Step {i}: {step}" for i, step in enumerate(reasoning_steps, 1)
        ]
        return "\n".join(numbered)

    # ── Tree Operations ────────────────────────────────────────────────

    def add_child(self, thought: str, **kwargs) -> "TreeNode":
        """Create and attach a new child node.

        Args:
            thought: The reasoning step for the child.
            **kwargs: Additional TreeNode field overrides.

        Returns:
            The newly created child TreeNode.
        """
        child = TreeNode(
            thought=thought,
            depth=self.depth + 1,
            parent=self,
            **kwargs,
        )
        self.children.append(child)
        return child

    def get_leaf_nodes(self) -> list["TreeNode"]:
        """Return all leaf nodes in the subtree rooted at this node."""
        if not self.children:
            return [self]
        leaves: list[TreeNode] = []
        for child in self.children:
            leaves.extend(child.get_leaf_nodes())
        return leaves

    def get_subtree_size(self) -> int:
        """Return the total number of nodes in the subtree (including self)."""
        count = 1
        for child in self.children:
            count += child.get_subtree_size()
        return count

    # ── Comparison (for heapq / sorting) ───────────────────────────────

    def __lt__(self, other: "TreeNode") -> bool:
        """Compare by score (higher is better).

        Reversed so that heapq (min-heap) pops the *lowest*-scored node
        first, which is useful for maintaining a beam of top-k.
        """
        return self.score < other.score

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TreeNode):
            return NotImplemented
        return self.node_id == other.node_id

    def __hash__(self) -> int:
        return hash(self.node_id)

    # ── Display ────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        thought_preview = (
            self.thought[:50] + "…" if len(self.thought) > 50 else self.thought
        )
        return (
            f"TreeNode(id={self.node_id}, depth={self.depth}, "
            f"score={self.score:.3f}, thought='{thought_preview}')"
        )

    def display_tree(self, indent: int = 0) -> str:
        """Return a pretty-printed representation of the subtree.

        Args:
            indent: Current indentation level (used for recursion).

        Returns:
            Multi-line string showing tree structure with scores.
        """
        prefix = "  " * indent
        connector = "├── " if indent > 0 else ""
        thought_preview = (
            self.thought[:60] + "…" if len(self.thought) > 60 else self.thought
        )
        line = (
            f"{prefix}{connector}[{self.node_id}] "
            f"(d={self.depth}, s={self.score:.3f}) "
            f"{thought_preview}"
        )
        lines = [line]
        for child in self.children:
            lines.append(child.display_tree(indent + 1))
        return "\n".join(lines)
