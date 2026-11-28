// Copyright © 2026 Apple Inc.

import MLX
import MLXLMCommon
import Testing

@testable import MLXGuidedGeneration

/// What the budget guard reports, and when it arms.
@Suite(.serialized)
struct BudgetGuardSignalTests {

    static let h9 = ClosingZoneRegressionTests.h9
    static let h10 = ClosingZoneRegressionTests.h10
    static let colorAndNumber =
        #"{"type":"object","properties":{"c":{"type":"string","enum":["red","green","gray"]},"k":{"type":"integer"}},"required":["c","k"],"additionalProperties":false}"#
    static let selfRecursive =
        ##"{"type":"object","properties":{"child":{"$ref":"#"}},"required":["child"]}"##

    /// Pieces that make the completion shorter than the model's bytes, so the
    /// budget can end right after a checkpoint inside the enum value.
    static let colorTokenizer = HarnessTokenizer(
        pieces: [#"{"c":""#, #"n","k":"#, #"y","k":"#])

    // MARK: - Enum values

    /// A completion that starts with the forced tail ends the model's string:
    /// the cut is not in the string and the field is not synthesized.
    @Test func forcedTailCompletesTheString() {
        var tracker = JSONLexicalTracker()
        tracker.consume(Array(#"{"c":"gree"#.utf8))
        let completion = Array(#"n","k":0}"#.utf8)

        let (cut, path) = BudgetGuard.classify(
            tracker, wanted: Array("n".utf8), completion: completion)
        #expect(cut == .structure)
        #expect(path == "")
        #expect(
            BudgetGuard.synthesizedPaths(from: tracker, completion: completion) == ["/k"])
    }

    /// The budget ends right after the model decided `green`: the value comes
    /// out whole, and only `k` is the guard's.
    ///
    /// Without fast-forward every model byte is a token. At `gree` the
    /// completion `n","k":0}` is 3 tokens (10 + 3 = 13). At `green` it is 8
    /// (11 + 8 = 19 > 13), so the guard closes from `gree`.
    @Test func budgetEndsInsideADecidedEnum() throws {
        let tokenizer = Self.colorTokenizer
        let run = try Stream.withNewDefaultStream(device: .cpu) {
            try runLoop(
                source: .jsonSchema(Self.colorAndNumber), tokenizer: tokenizer,
                policy: .script(#"{"c":"green","k":7}"#), maxTokens: 13, fastForward: false,
                budgetGuard: true)
        }
        let info = ClosingZoneRegressionTests.describe(run)
        #expect(run.error == nil, "\(info)")
        #expect(run.result?.isComplete == true, "\(info)")
        #expect(run.text == #"{"c":"green","k":0}"#, "\(info)")
        #expect(run.tokenIDs.count == 13, "\(info)")
        let closure = run.result?.closure
        #expect(closure?.cut == .structure, "\(info)")
        #expect(closure?.path == "", "\(info)")
        #expect(closure?.synthesizedPaths == ["/k"], "\(info)")
        #expect(closure?.forcedTokenCount == 3, "\(info)")
        #expect(closure?.discardedTokenCount == 1, "\(info)")
        #expect(try isCompleteInstance(run.text, schema: Self.colorAndNumber, tokenizer: tokenizer))
    }

    /// The budget ends while the model's prefix `gre` still fits two values
    /// before that point: the guard drops the string and writes `c` itself.
    ///
    /// The last checkpoint is after `{` (1 + 11 = 12). At `gre` the completion
    /// needs 4 tokens (9 + 4 = 13 > 12).
    @Test func budgetEndsInsideAnUndecidedEnum() throws {
        let tokenizer = Self.colorTokenizer
        let run = try Stream.withNewDefaultStream(device: .cpu) {
            try runLoop(
                source: .jsonSchema(Self.colorAndNumber), tokenizer: tokenizer,
                policy: .script(#"{"c":"green","k":7}"#), maxTokens: 12, fastForward: false,
                budgetGuard: true)
        }
        let info = ClosingZoneRegressionTests.describe(run)
        #expect(run.error == nil, "\(info)")
        #expect(run.result?.isComplete == true, "\(info)")
        #expect(run.text == #"{"c":"gray","k":0}"#, "\(info)")
        let closure = run.result?.closure
        #expect(closure?.cut == .structure, "\(info)")
        #expect(closure?.path == "", "\(info)")
        #expect(closure?.synthesizedPaths == ["/c", "/k"], "\(info)")
        #expect(closure?.discardedTokenCount == 8, "\(info)")
    }

    // MARK: - Guard status

    /// With `budgetGuard: false`, `generate` runs the closing zones as `run`
    /// does, and reports the incomplete output instead of throwing.
    @Test func notRequestedRunsTheZones() throws {
        let script = #"{"n":7,"s":"x"}"#
        let zones = try runAdapterLike(
            schema: Self.h9, policy: .script(script), maxTokens: 64, budgetGuard: nil)
        let run = try runAdapterLike(
            schema: Self.h9, policy: .script(script), maxTokens: 64, budgetGuard: false)
        #expect((zones.error as? GuidedGenerationError) == .incompleteOutput)
        #expect(run.error == nil)
        #expect(run.result?.guardStatus == .notRequested)
        #expect(run.result?.isComplete == false)
        #expect(run.result?.minimumTokens == nil)
        #expect(run.tokenIDs == zones.tokenIDs)
    }

    /// No completion exists for a required self-reference.
    @Test func noCompletionRunsTheZones() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let zones = try runLoop(
                source: .jsonSchema(Self.selfRecursive), policy: .prefer([0x7B]), maxTokens: 32)
            let run = try runLoop(
                source: .jsonSchema(Self.selfRecursive), policy: .prefer([0x7B]), maxTokens: 32,
                budgetGuard: true)
            #expect((zones.error as? GuidedGenerationError) == .incompleteOutput)
            #expect(run.error == nil)
            #expect(run.result?.guardStatus == .noCompletion)
            #expect(run.result?.isComplete == false)
            #expect(run.tokenIDs == zones.tokenIDs)
        }
    }

    /// The shortest completion of H9 is `{"n":0,"s":""}`, 14 tokens.
    @Test func budgetBelowMinimumRunsTheZones() throws {
        let script = #"{"n":7,"s":"x"}"#
        let zones = try runAdapterLike(
            schema: Self.h9, policy: .script(script), maxTokens: 10, budgetGuard: nil)
        let run = try runAdapterLike(
            schema: Self.h9, policy: .script(script), maxTokens: 10)
        #expect(run.error == nil)
        #expect(run.result?.guardStatus == .budgetBelowMinimum)
        #expect(run.result?.minimumTokens == 14)
        #expect(run.result?.isComplete == (zones.error == nil))
        #expect(run.tokenIDs == zones.tokenIDs)
    }

    /// An EOS outside the vocabulary leaves the grammar without a stop token:
    /// `run` and `generate` fail the same way on the complete output.
    @Test func stopTokenUnregisteredRunsTheZones() throws {
        let tokenizer = HarnessTokenizer()
        let unregistered: ([Int]) throws -> GrammarTokenizer = { _ in
            try GrammarTokenizer(
                vocab: tokenizer.grammarVocabulary, vocabType: .byteFallback, eosTokenId: 300,
                stopTokenIds: [])
        }
        try Stream.withNewDefaultStream(device: .cpu) {
            let script = #"{"n":7,"s":"x"}"#
            let zones = try runLoop(
                source: .jsonSchema(Self.h9), policy: .script(script), maxTokens: 64,
                grammarTokenizer: unregistered)
            let run = try runLoop(
                source: .jsonSchema(Self.h9), policy: .script(script), maxTokens: 64,
                budgetGuard: true, grammarTokenizer: unregistered)
            #expect((zones.error as? GuidedGenerationError) == .noAllowedToken(stopTokenIds: []))
            #expect((run.error as? GuidedGenerationError) == .noAllowedToken(stopTokenIds: []))
            #expect(run.text == script)
            #expect(run.tokenIDs == zones.tokenIDs)
        }
    }

    // MARK: - Undeclared stops

    /// `x` is a stop of the loop but text to a grammar that knows only the
    /// EOS. The guard masks it until the output can end, so the model's next
    /// choices close the string; `run` ends inside it (`{"s":"`).
    @Test func undeclaredStopWaitsForACompleteOutput() throws {
        let tokenizer = HarnessTokenizer()
        let run = try Stream.withNewDefaultStream(device: .cpu) {
            try runLoop(
                source: .jsonSchema(ClosingZoneRegressionTests.oneString),
                policy: .then(prefix: #"{"s":""#, .prefer([0x78, 0x22, 0x7D, 0xFF])),
                maxTokens: 64, eosTokenIds: [0x78], budgetGuard: true,
                grammarTokenizer: { _ in try tokenizer.makeGrammarTokenizer() })
        }
        let info = ClosingZoneRegressionTests.describe(run)
        #expect(run.error == nil, "\(info)")
        #expect(run.result?.guardStatus == .active, "\(info)")
        #expect(run.text == #"{"s":""}"#, "\(info)")
        #expect(
            try isCompleteInstance(
                run.text, schema: ClosingZoneRegressionTests.oneString, tokenizer: tokenizer),
            "\(info)")
        #expect(run.result?.closure == nil, "\(info)")
    }

    // MARK: - Any logits

    /// NaN and -inf rows still give a complete instance. With -inf everywhere
    /// the first sample is outside the mask, so the guard writes the whole value.
    @Test(arguments: [BudgetGuardSignalTests.h9, BudgetGuardSignalTests.h10])
    func anyLogitsGiveACompleteInstance(schema: String) throws {
        let tokenizer = HarnessTokenizer()
        for policy in [LogitsPolicy.nanRow, .allMinusInfinity] {
            let run = try runAdapterLike(schema: schema, policy: policy, maxTokens: 64)
            let info = ClosingZoneRegressionTests.describe(run)
            #expect(run.error == nil, "\(info)")
            #expect(run.result?.guardStatus == .active, "\(info)")
            #expect(run.result?.isComplete == true, "\(info)")
            #expect(run.tokenIDs.count <= 64, "\(info)")
            #expect(
                try isCompleteInstance(run.text, schema: schema, tokenizer: tokenizer), "\(info)")
            if case .allMinusInfinity = policy {
                let closure = run.result?.closure
                #expect(closure?.reason == .invalidSample, "\(info)")
                #expect(closure?.cut == .value, "\(info)")
                #expect(closure?.path == "", "\(info)")
                #expect(closure?.synthesizedPaths == [""], "\(info)")
                #expect(closure?.forcedTokenCount == run.result?.minimumTokens, "\(info)")
            }
        }
    }
}

/// The consumer stops while fast-forward tokens are emitted, with the closing zones.
@Suite(.serialized)
struct ZonesConsumerStopTests {

    /// After `a` the grammar forces `bcdef`; fast-forward emits `bcde`. `emit`
    /// stops on `b`: nothing more is emitted and the model is never fed.
    @Test func consumerStopDuringFastForward() throws {
        try Stream.withNewDefaultStream(device: .cpu) {
            let run = try runLoop(
                source: .grammar(#"root ::= "abcdef""#), policy: .script("abcdef"),
                maxTokens: 64, stopAfterEmits: 2)
            #expect(run.error == nil)
            #expect(run.returnedCount == 1)
            #expect(run.text == "ab")
            #expect(run.tokenIDs == [0x61, 0x62])
            #expect(run.fed == [])
            #expect(run.modelCalls == 1)
        }
    }
}
