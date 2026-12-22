# Fix rope distances when the same leaf appears at several positions

This repository is swift-collections. Its `_RopeModule` module has `Rope<Element>`, a B-tree whose nodes
are reference counted and shared copy-on-write, and `BigString`, which stores its text in a `Rope`.

A rope can contain the same leaf node at more than one position in its tree. That happens, for example,
after appending a rope (or a `BigString`) to itself, `big.append(contentsOf: big)`, or after inserting a
slice of a `BigString` into that same string. In such trees, distance computations go wrong:
`Rope.distance(from:to:in:)` can return a value computed as if both indices were in the same leaf
although they are at different positions of the tree. Through it, `BigString.distance(from:to:)`,
`big.unicodeScalars.distance(from:to:)`, `big.utf16.distance(from:to:)` and `big.index(_:offsetBy:)`
return wrong results after such operations, including indices whose `utf8Offset` does not match their
position.

For example, with `flat = String(repeating: "abcdefghij", count: 5000)`, `var big = BigString(flat)` and
`big.append(contentsOf: big)`, the indices `i` and `j` at character offsets 1358 and 51353 must give
`big.distance(from: i, to: j) == 49995`, `big.distance(from: j, to: i) == -49995`, the same 49995 for the
Unicode scalar and UTF-16 views, and `big.index(i, offsetBy: 49995) == j` with `utf8Offset` 51353.

Fix `Rope` so that distances and index offsets are correct for every rope, including ropes that share
nodes between positions, in every metric, for both directions. Keep the fast path for two indices that
really address the same leaf position (it matters for performance), and keep the public API unchanged;
adding internal helpers is fine.
