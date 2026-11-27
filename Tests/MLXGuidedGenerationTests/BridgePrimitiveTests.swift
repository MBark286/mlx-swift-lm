// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXGuidedGeneration

/// Probing with `completes(with:)`, and rolling back a fast-forward commit,
/// leave the matcher exactly as it was.
@Suite
struct BridgePrimitiveTests {

    static let h10 =
        #"{"type":"object","properties":{"answerInContext":{"type":"boolean"},"text":{"type":"string"},"citedPassages":{"type":"array","items":{"type":"integer"}}},"required":["answerInContext","text","citedPassages"],"additionalProperties":false}"#
    static let h14 =
        #"{"type":"object","properties":{"code":{"type":"string","minLength":3,"maxLength":8}},"required":["code"],"additionalProperties":false}"#

    struct Probe: Sendable, CustomTestStringConvertible {
        let schema: String
        let prefix: String
        let bytes: String
        let completes: Bool
        var testDescription: String { "\(prefix) + \(bytes)" }
    }

    static let probes: [Probe] = [
        Probe(
            schema: h10, prefix: #"{"answerInContext":true,"text":"ab"#,
            bytes: #"","citedPassages":[]}"#, completes: true),
        Probe(
            schema: h10, prefix: #"{"answerInContext":true,"text":"ab"#, bytes: "x",
            completes: false),
        Probe(
            schema: h10, prefix: #"{"answerInContext":true,"text":"ab"#, bytes: #""}"#,
            completes: false),
        Probe(
            schema: h10, prefix: #"{"answerInContext":true,"text":"ab","citedPassages":[1"#,
            bytes: ",2]}", completes: true),
        Probe(
            schema: h10, prefix: #"{"answerInContext":true,"text":"ab","citedPassages":[1"#,
            bytes: "]", completes: false),
        Probe(schema: h14, prefix: #"{"code":"a"#, bytes: #"bc"}"#, completes: true),
        Probe(schema: h14, prefix: #"{"code":"a"#, bytes: #""}"#, completes: false),
        Probe(schema: h14, prefix: #"{"code":"a"#, bytes: #"bcdefghij"}"#, completes: false),
        Probe(schema: h14, prefix: #"{"code":"abcdefgh"#, bytes: #""}"#, completes: true),
    ]

    @Test(arguments: BridgePrimitiveTests.probes)
    func completesLeavesTheMatcherAsItWas(probe: Probe) throws {
        let constraint = try GrammarConstraint(
            tokenizer: HarnessTokenizer().makeGrammarTokenizer(), jsonSchema: probe.schema)
        try constraint.acceptBytes(Array(probe.prefix.utf8))
        let before = try constraint.computeRawMask().mask

        #expect(try constraint.completes(with: Array(probe.bytes.utf8)) == probe.completes)
        #expect(try constraint.completes(with: Array(probe.bytes.utf8)) == probe.completes)
        #expect(try constraint.computeRawMask().mask == before)
    }

    /// Each commit is first tried, rolled back by `1 + fast-forward tokens`,
    /// and checked against the mask from before.
    @Test(arguments: [
        (BridgePrimitiveTests.h10, #"{"answerInContext":true,"text":"ab","citedPassages":[1]}"#),
        (BridgePrimitiveTests.h14, #"{"code":"abc"}"#),
    ])
    func fastForwardCommitRollsBackExactly(schema: String, output: String) throws {
        let host = HarnessTokenizer()
        let constraint = try GrammarConstraint(
            tokenizer: host.makeGrammarTokenizer(), jsonSchema: schema, fastForward: true,
            hostTokenizer: host)
        let target = Array(output.utf8).map(Int32.init)

        var position = 0
        var sawFastForward = false
        while position < target.count {
            let before = try constraint.computeRawMask().mask
            let tried = try constraint.commitToken(target[position])
            try constraint.rollback(Int32(1 + tried.tokens.count))
            #expect(try constraint.computeRawMask().mask == before, "at byte \(position)")

            let result = try constraint.commitToken(target[position])
            #expect(result.tokens == tried.tokens)
            let end = position + 1 + result.tokens.count
            try #require(end <= target.count)
            #expect(result.tokens == Array(target[(position + 1) ..< end]))
            sawFastForward = sawFastForward || !result.tokens.isEmpty
            position = end
        }
        #expect(sawFastForward)
    }

    /// `}` after a complete integer is rejected; the mask and `canStop()`
    /// stay as they were.
    @Test func completesRejectedOnCompleteStateLeavesState() throws {
        let constraint = try GrammarConstraint(
            tokenizer: HarnessTokenizer().makeGrammarTokenizer(),
            jsonSchema: #"{"type":"integer"}"#)
        _ = try constraint.commitToken(0x37)
        let before = try constraint.computeRawMask().mask
        #expect(try constraint.canStop())

        #expect(try !constraint.completes(with: [0x7D]))
        #expect(try constraint.computeRawMask().mask == before)
        #expect(try constraint.canStop())
    }
}
