import pytest

from finchge.grammar import Grammar
from finchge.grammar.derivation_tree import TreeNode
from finchge.grammar.tree_generator import TreeGenerator

# x + y : 9 nodes, depth 4
TREE = "6:<expr>{6:<expr>{5:<var>{1:x}},4:<op>{1:+},6:<expr>{5:<var>{1:y}}}"


@pytest.fixture
def grammar():
    return Grammar(
        grammar_str="""<expr> ::= <expr><op><expr> | <var>
        <op> ::= + | -
        <var> ::= x | y
        """
    )


def test_no_node_limit_by_default(grammar):
    tg = TreeGenerator(grammar=grammar, max_tree_depth=10)
    assert tg.max_tree_nodes is None
    assert tg.within_limits(TreeNode.from_string(TREE))


def test_within_limits_checks_depth(grammar):
    tree = TreeNode.from_string(TREE)
    assert TreeGenerator(grammar=grammar, max_tree_depth=4).within_limits(tree)
    assert not TreeGenerator(grammar=grammar, max_tree_depth=3).within_limits(tree)


def test_within_limits_checks_node_count(grammar):
    tree = TreeNode.from_string(TREE)
    fits = TreeGenerator(grammar=grammar, max_tree_depth=10, max_tree_nodes=9)
    too_small = TreeGenerator(grammar=grammar, max_tree_depth=10, max_tree_nodes=8)
    assert fits.within_limits(tree)
    assert not too_small.within_limits(tree)


def test_max_tree_nodes_must_be_positive(grammar):
    with pytest.raises(ValueError, match="max_tree_nodes"):
        TreeGenerator(grammar=grammar, max_tree_depth=10, max_tree_nodes=0)
