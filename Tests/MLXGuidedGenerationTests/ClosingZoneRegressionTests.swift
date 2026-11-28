// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXGuidedGeneration

/// The closing-zone defects, run with the adapter's reserves and biases and
/// the budget guard. Every byte is one token.
@Suite(.serialized)
struct ClosingZoneRegressionTests {

    static let h9 =
        #"{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n","s"],"additionalProperties":false}"#
    static let h10 =
        #"{"type":"object","properties":{"answerInContext":{"type":"boolean"},"text":{"type":"string"},"citedPassages":{"type":"array","items":{"type":"integer"}}},"required":["answerInContext","text","citedPassages"],"additionalProperties":false}"#
    static let integerArray =
        #"{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"}}},"required":["a"],"additionalProperties":false}"#
    static let oneString =
        #"{"type":"object","properties":{"s":{"type":"string"}},"required":["s"],"additionalProperties":false}"#
    static let withConst =
        #"{"type":"object","properties":{"name":{"const":"t"},"n":{"type":"integer"},"s":{"type":"string"}},"required":["name","n","s"],"additionalProperties":false}"#

    static func describe(_ run: GuidedRun) -> String {
        let error = run.error.map { "\($0)" } ?? "none"
        let closure = run.result?.closure.map { "\($0)" } ?? "none"
        return "error \(error), \(run.tokenIDs.count) tokens, closure \(closure), text \(run.text)"
    }

    static func object(_ text: String) -> [String: Any]? {
        (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any]
    }

    /// The guard was armed and the output is complete.
    static func expectGuardedAndComplete(_ run: GuidedRun, _ info: String) {
        #expect(run.error == nil, "\(info)")
        #expect(run.result?.guardStatus == .active, "\(info)")
        #expect(run.result?.isComplete == true, "\(info)")
        #expect(run.result?.tokenCount == run.tokenIDs.count, "\(info)")
    }

    static func expectClosure(
        _ run: GuidedRun, cut: GuidedBudgetClosure.Cut, path: String,
        synthesized: [String], discarded: Int, _ info: String
    ) {
        let closure = run.result?.closure
        #expect(closure?.cut == cut, "\(info)")
        #expect(closure?.reason == .budget, "\(info)")
        #expect(closure?.path == path, "\(info)")
        #expect(closure?.synthesizedPaths == synthesized, "\(info)")
        #expect(closure?.discardedTokenCount == discarded, "\(info)")
    }

    /// Defect 2: an integer that is not the last value ends with its comma.
    @Test func nonFinalIntegerCompletes() throws {
        let script = #"{"n":7,"s":"x"}"#
        let run = try runAdapterLike(schema: Self.h9, policy: .script(script), maxTokens: 64)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.text == script, "\(info)")
        #expect(run.result?.closure == nil, "\(info)")
    }

    /// Defect 1: digits do not beat the comma near the limit.
    @Test func integerArrayKeepsWholeNumbers() throws {
        let numbers = (100 ... 199).map(String.init).joined(separator: ",")
        let run = try runAdapterLike(
            schema: Self.integerArray, policy: .script(#"{"a":["# + numbers + "]}"),
            maxTokens: 320)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.tokenIDs.count == 319, "\(info)")
        #expect(Self.object(run.text)?["a"] as? [Int] == Array(100 ... 177), "\(info)")
        Self.expectClosure(
            run, cut: .structure, path: "/a", synthesized: [], discarded: 2, info)
    }

    /// Defect 3: a closing brace inside a string is content, not a way out.
    @Test func braceInsideStringIsContent() throws {
        let run = try runAdapterLike(
            schema: Self.oneString, policy: .then(prefix: #"{"s":""#, .prefer([0x61, 0x7D])),
            maxTokens: 320)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.tokenIDs.count == 320, "\(info)")
        #expect(
            Self.object(run.text)?["s"] as? String == String(repeating: "a", count: 312), "\(info)")
        Self.expectClosure(run, cut: .string, path: "/s", synthesized: [], discarded: 1, info)
    }

    /// Defect 4: a long string is not cut at three quarters of the budget.
    @Test func longTextIsNotCutEarly() throws {
        let script = #"{"s":""# + String(repeating: "a", count: 400) + #""}"#
        let run = try runAdapterLike(
            schema: Self.oneString, policy: .script(script), maxTokens: 320)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.tokenIDs.count == 320, "\(info)")
        #expect(
            Self.object(run.text)?["s"] as? String == String(repeating: "a", count: 312), "\(info)")
        Self.expectClosure(run, cut: .string, path: "/s", synthesized: [], discarded: 1, info)
    }

    static let halfBudgetScript =
        #"{"answerInContext":true,"text":""# + String(repeating: "a", count: 300)
        + #"","citedPassages":[1]}"#

    /// Defect 5: a reserve larger than half the budget is not a hard zone
    /// everywhere. The forced tokens never reach the model.
    @Test func halfBudgetIsNotAHardZone() throws {
        let run = try runAdapterLike(
            schema: Self.h10, policy: .script(Self.halfBudgetScript), maxTokens: 256)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.tokenIDs.count == 256, "\(info)")
        let value = Self.object(run.text)
        #expect(value?["text"] as? String == String(repeating: "a", count: 203), "\(info)")
        #expect(value?["citedPassages"] as? [Int] == [], "\(info)")
        Self.expectClosure(
            run, cut: .string, path: "/text", synthesized: ["/citedPassages"], discarded: 1, info)

        // The model got its emitted tokens, then the discarded one, one per call.
        let closure = try #require(run.result?.closure)
        let modelTokens = run.tokenIDs.count - closure.forcedTokenCount
        #expect(closure.forcedTokenCount == 21, "\(info)")
        #expect(run.fed.count == modelTokens + closure.discardedTokenCount, "\(info)")
        #expect(run.fed.starts(with: run.tokenIDs.prefix(modelTokens)), "\(info)")
        #expect(run.modelCalls == 1 + run.fed.count, "\(info)")
    }

    /// `emit` returning false during the forced phase ends the run without a closure.
    @Test func consumerStopDuringForcedPhase() throws {
        let run = try runAdapterLike(
            schema: Self.h10, policy: .script(Self.halfBudgetScript), maxTokens: 256,
            stopAfterEmits: 236)
        let info = Self.describe(run)
        #expect(run.error == nil, "\(info)")
        #expect(run.result?.stoppedByConsumer == true, "\(info)")
        #expect(run.result?.isComplete == false, "\(info)")
        #expect(run.result?.closure == nil, "\(info)")
        #expect(run.result?.tokenCount == 235, "\(info)")
    }

    /// Defect 6: a `const` property without `type` does not inflate the reserve.
    @Test func reserveKnowsConst() throws {
        let script = #"{"name":"t","n":7,"s":"x"}"#
        let run = try runAdapterLike(
            schema: Self.withConst, policy: .script(script), maxTokens: 256)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.text == script, "\(info)")
        #expect(run.result?.closure == nil, "\(info)")
    }

    /// Control for `reserveKnowsConst`: the same object without `name` (H9).
    @Test func reserveControlWithoutConst() throws {
        let script = #"{"n":7,"s":"x"}"#
        let run = try runAdapterLike(schema: Self.h9, policy: .script(script), maxTokens: 256)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.text == script, "\(info)")
        #expect(run.result?.closure == nil, "\(info)")
    }

    /// Issue #749: a flood of whitespace still closes the array.
    @Test func whitespaceFloodStillCloses() throws {
        let run = try runAdapterLike(
            schema: Self.integerArray, policy: .then(prefix: #"{"a":[1"#, .prefer([0x20])),
            maxTokens: 64, magnitude: 1e6)
        let info = Self.describe(run)
        Self.expectGuardedAndComplete(run, info)
        #expect(run.tokenIDs.count == 64, "\(info)")
        #expect(run.text == #"{"a":[1"# + String(repeating: " ", count: 55) + "]}", "\(info)")
        #expect(Self.object(run.text)?["a"] as? [Int] == [1], "\(info)")
        Self.expectClosure(
            run, cut: .structure, path: "/a", synthesized: [], discarded: 1, info)
    }
}
