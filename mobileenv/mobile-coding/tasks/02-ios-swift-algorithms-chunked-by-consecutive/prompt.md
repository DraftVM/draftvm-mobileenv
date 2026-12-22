# Make `chunked(by:)` compare consecutive elements

This repository is swift-algorithms (module `Algorithms`, file `Sources/Algorithms/Chunked.swift`).
`chunked(by:)` splits a collection into chunks of consecutive elements for which a predicate
`belongInSameGroup: (Element, Element) -> Bool` holds. It exists in two forms:

- eager: `Collection.chunked(by:) rethrows -> [SubSequence]`;
- lazy: `LazyCollectionProtocol.chunked(by:) -> ChunkedBy<Elements, Element>`, a `Collection` that is also a
  `BidirectionalCollection` when the base is.

The documented contract is that the predicate is called on each pair of *adjacent* elements: a new chunk
starts exactly where `belongInSameGroup(previous, next)` returns `false`. The current implementation instead
compares every element with the *first* element of the chunk being built. Predicates that are not
transitive show the bug: `[1, 2, 3, 4, 6, 7, 8, 9].chunked(by: { $1 - $0 == 1 })` returns
`[[1, 2], [3, 4], [6, 7], [8, 9]]`, while the correct answer is `[[1, 2, 3, 4], [6, 7, 8, 9]]`.

Fix every path so that the predicate always receives two neighbouring elements of the base collection, the
earlier one as the first argument:

1. the eager `chunked(by:)`;
2. the lazy `ChunkedBy` collection walked forward (`startIndex`, `index(after:)`, iteration);
3. the lazy `ChunkedBy` collection walked backward (`index(before:)`, for example through `.reversed()`),
   which must find exactly the same chunk boundaries as the forward walk, so that
   `[1, 2, 3, 4, 6, 7, 8, 9].lazy.chunked(by: { $1 - $0 == 1 }).reversed()` yields
   `[[6, 7, 8, 9], [1, 2, 3, 4]]`.

Index traversal of the lazy collection must stay consistent (forward and backward walks visit the same
indices, `distance` and `count` agree). `chunked(on:)`, `chunks(ofCount:)` and the public API must keep their
current behaviour.
