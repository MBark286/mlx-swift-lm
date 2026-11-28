// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXGuidedGeneration

/// Completions the proposer offers on the byte vocabulary.
@Suite
struct CompletionProposerTests {

    static let oneString =
        #"{"type":"object","properties":{"s":{"type":"string"}},"required":["s"],"additionalProperties":false}"#
    static let longString =
        #"{"type":"object","properties":{"s":{"type":"string","minLength":5}},"required":["s"],"additionalProperties":false}"#
    static let h9 =
        #"{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n","s"],"additionalProperties":false}"#
    static let oneBoolean =
        #"{"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"],"additionalProperties":false}"#
    static let freeObject = #"{"type":"object"}"#
    static let colors =
        #"{"type":"object","properties":{"s":{"type":"string","enum":["red","green","gray"]}},"required":["s"],"additionalProperties":false}"#
    static let oneValue =
        #"{"type":"object","properties":{"s":{"type":"string","const":"hello"}},"required":["s"],"additionalProperties":false}"#
    static let quoteInside =
        #"{"type":"object","properties":{"s":{"type":"string","const":"a\"b"}},"required":["s"],"additionalProperties":false}"#
    static let partialPattern =
        #"{"type":"object","properties":{"s":{"type":"string","pattern":"^ab[cd]$"}},"required":["s"],"additionalProperties":false}"#
    static let h10 =
        #"{"type":"object","properties":{"answerInContext":{"type":"boolean"},"text":{"type":"string"},"citedPassages":{"type":"array","items":{"type":"integer"}}},"required":["answerInContext","text","citedPassages"],"additionalProperties":false}"#

    /// A constraint and a tracker that both took `prefix`.
    struct Session {
        let tokenizer: GrammarTokenizer
        let constraint: GrammarConstraint
        var tracker = JSONLexicalTracker()
        var proposer = CompletionProposer(excluded: [])

        init(schema: String, prefix: String) throws {
            tokenizer = try HarnessTokenizer().makeGrammarTokenizer()
            constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: schema)
            try write(prefix)
        }

        /// The model's bytes: the matcher, the tracker and the proposer see them.
        mutating func write(_ text: String) throws {
            let bytes = Array(text.utf8)
            try constraint.acceptBytes(bytes)
            tracker.consume(bytes)
            proposer.record(stepBytes: bytes)
        }

        mutating func propose() throws -> CompletionProposer.Proposal? {
            try proposer.propose(
                at: tracker, constraint: constraint, tokenizer: tokenizer, remainingTokens: 64)
        }
    }

    struct Named: Sendable, CustomTestStringConvertible {
        let name: String
        let schema: String
        let prefix: String
        /// The exact completion, or nil when none is expected.
        let completion: String?
        var testDescription: String { name }
    }

    static let named: [Named] = [
        Named(name: "free string", schema: oneString, prefix: #"{"s":"ab"#, completion: #""}"#),
        Named(name: "minLength 5", schema: longString, prefix: #"{"s":"ab"#, completion: nil),
        Named(
            name: "non-final integer", schema: h9, prefix: #"{"n":12"#,
            completion: #","s":""}"#),
        Named(name: "half a literal", schema: oneBoolean, prefix: #"{"b":fal"#, completion: "se}"),
        Named(name: "free object", schema: freeObject, prefix: "{", completion: "}"),
        Named(name: "complete document", schema: oneString, prefix: #"{"s":"ab"}"#, completion: ""),
        Named(name: "enum decided", schema: colors, prefix: #"{"s":"gre"#, completion: #"en"}"#),
        Named(name: "enum ambiguous", schema: colors, prefix: #"{"s":"g"#, completion: nil),
        Named(
            name: "enum after the opening quote", schema: colors, prefix: #"{"s":""#,
            completion: nil),
        Named(name: "const", schema: oneValue, prefix: #"{"s":""#, completion: #"hello"}"#),
        Named(
            name: "escaped quote", schema: quoteInside, prefix: #"{"s":"a"#, completion: #"\"b"}"#),
        Named(
            name: "pattern forced in part", schema: partialPattern, prefix: #"{"s":"a"#,
            completion: nil),
    ]

    @Test(arguments: CompletionProposerTests.named)
    func namedCase(row: Named) throws {
        var session = try Session(schema: row.schema, prefix: row.prefix)
        let proposal = try session.propose()
        guard let expected = row.completion else {
            #expect(proposal == nil)
            return
        }
        let bytes = Array(expected.utf8)
        #expect(
            proposal == CompletionProposer.Proposal(bytes: bytes, tokens: bytes.map(Int32.init)))

        // The completion ends the grammar on a fresh constraint.
        let fresh = try GrammarConstraint(
            tokenizer: session.tokenizer, jsonSchema: row.schema)
        try fresh.acceptBytes(Array(row.prefix.utf8) + bytes)
        #expect(try fresh.canStop())
    }

    /// Inside `text` the second proposal reuses the first; after the model
    /// follows it up to `[`, the closing tail is reused. One walk in all.
    @Test func reuseSkipsTheWalk() throws {
        var session = try Session(schema: Self.h10, prefix: #"{"answerInContext":true,"text":"ab"#)
        let first = try session.propose()
        #expect(first?.bytes == Array(#"","citedPassages":[]}"#.utf8))
        #expect(session.proposer.walkCount == 1)

        try session.write("c")
        #expect(try session.propose() == first)
        #expect(session.proposer.walkCount == 1)

        try session.write(#"","citedPassages":["#)
        #expect(try session.propose()?.bytes == Array("]}".utf8))
        #expect(session.proposer.walkCount == 1)
    }

    /// A special token is never part of a completion, even when it is the
    /// longest match: the proposer encodes again without it.
    @Test func specialTokensAreExcluded() throws {
        let host = HarnessTokenizer(pieces: [#""}"#])
        let tokenizer = try host.makeGrammarTokenizer()
        #expect(tokenizer.decodedBytes(of: 256) == Array(#""}"#.utf8))
        for (special, tokens) in [(false, [Int32(256)]), (true, [0x22, 0x7D])] {
            let constraint = try GrammarConstraint(tokenizer: tokenizer, jsonSchema: Self.oneString)
            let prefix = Array(#"{"s":"ab"#.utf8)
            try constraint.acceptBytes(prefix)
            var tracker = JSONLexicalTracker()
            tracker.consume(prefix)
            var proposer = CompletionProposer(excluded: []) { special && $0 == 256 }
            let proposal = try proposer.propose(
                at: tracker, constraint: constraint, tokenizer: tokenizer, remainingTokens: 64)
            #expect(proposal?.tokens == tokens)
        }
    }

    /// A completion that starts with the forced tail is never reused.
    @Test func forcedTailIsNotReused() throws {
        var session = try Session(schema: Self.colors, prefix: #"{"s":"gre"#)
        let first = try session.propose()
        #expect(first?.bytes == Array(#"en"}"#.utf8))
        #expect(try session.propose() == first)
        #expect(session.proposer.walkCount == 2)
    }
}
