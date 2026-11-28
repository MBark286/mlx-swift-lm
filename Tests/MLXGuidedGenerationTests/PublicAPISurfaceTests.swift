// Copyright © 2026 Apple Inc.
//
// Pins the deliberate public API of MLXGuidedGeneration. Uses a NON-@testable
// import so it fails to compile if any of these declarations is not `public`.

import MLX
import MLXGuidedGeneration
import Testing

@Suite
struct PublicAPISurfaceTests {

    @Test
    func grammarConstraintCompilesAndMasksThroughPublicAPI() throws {
        // GrammarTokenizer built from a 256-entry byte-fallback vocab via the
        // public VocabType enum (no CXGrammar import required by the caller).
        let vocab: [String] = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let tokenizer = try GrammarTokenizer(
            vocab: vocab,
            vocabType: .byteFallback,
            eosTokenId: 255
        )

        let constraint = try GrammarConstraint(
            tokenizer: tokenizer,
            jsonSchema: #"{ "type": "integer" }"#
        )

        let mask: MaskResult = try constraint.computeMask()
        #expect(!mask.mask.isEmpty)
        #expect(mask.isTerminated == false)
    }

    @Test
    func grammarErrorIsPublicAndTyped() {
        let error: GrammarError = .invalidJSONSchema("bad schema")
        guard case .invalidJSONSchema(let message) = error else {
            Issue.record("expected invalidJSONSchema")
            return
        }
        #expect(message == "bad schema")
    }

    @Test
    func grammarTokenizerInitializersArePublic() throws {
        let vocab: [String] = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let declaring = try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: 255, stopTokenIds: [0x78])
        #expect(declaring.vocabSize == 256)

        // The three-argument form stays an overload of its own.
        let eosOnly: ([String], VocabType, Int32) throws -> GrammarTokenizer =
            GrammarTokenizer.init(vocab:vocabType:eosTokenId:)
        #expect(try eosOnly(vocab, .byteFallback, 255).vocabSize == 256)
    }

    @Test
    func noAllowedTokenIsPublicAndComparable() {
        let error: GuidedGenerationError = .noAllowedToken(stopTokenIds: [120, 255])
        #expect(error == .noAllowedToken(stopTokenIds: [120, 255]))
        #expect(error != .incompleteOutput)
    }

    @Test
    func commitResultIsPublic() throws {
        let vocab: [String] = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let tokenizer = try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: 255)
        let constraint = try GrammarConstraint(
            tokenizer: tokenizer, jsonSchema: #"{ "type": "integer" }"#)
        _ = try constraint.computeMask()
        // "0" is ASCII 0x30 = token 48 in the byte-fallback vocab; a valid
        // first token for an integer. commitToken returns a public CommitResult.
        let result: CommitResult = try constraint.commitToken(48)
        #expect(result.isTerminated == true || result.isTerminated == false)
    }

    @Test
    func budgetGuardTypesArePublic() {
        let _: KeyPath<GuidedGenerationResult, Int> = \.tokenCount
        let _: KeyPath<GuidedGenerationResult, Bool> = \.isComplete
        let _: KeyPath<GuidedGenerationResult, Bool> = \.stoppedByConsumer
        let _: KeyPath<GuidedGenerationResult, GuidedGenerationResult.GuardStatus> =
            \.guardStatus
        let _: KeyPath<GuidedGenerationResult, Int?> = \.minimumTokens
        let _: KeyPath<GuidedGenerationResult, GuidedBudgetClosure?> = \.closure

        let _: KeyPath<GuidedBudgetClosure, GuidedBudgetClosure.Cut> = \.cut
        let _: KeyPath<GuidedBudgetClosure, GuidedBudgetClosure.Reason> = \.reason
        let _: KeyPath<GuidedBudgetClosure, String> = \.path
        let _: KeyPath<GuidedBudgetClosure, [String]> = \.synthesizedPaths
        let _: KeyPath<GuidedBudgetClosure, Int> = \.forcedTokenCount
        let _: KeyPath<GuidedBudgetClosure, Int> = \.discardedTokenCount

        _ = GuidedGenerationResult.GuardStatus.active
        _ = GuidedGenerationResult.GuardStatus.notRequested
        _ = GuidedGenerationResult.GuardStatus.noCompletion
        _ = GuidedGenerationResult.GuardStatus.budgetBelowMinimum
        _ = GuidedGenerationResult.GuardStatus.stopTokenUnregistered
        _ = GuidedBudgetClosure.Cut.string
        _ = GuidedBudgetClosure.Cut.value
        _ = GuidedBudgetClosure.Cut.structure
        _ = GuidedBudgetClosure.Cut.none
        _ = GuidedBudgetClosure.Reason.budget
        _ = GuidedBudgetClosure.Reason.invalidSample

        let zones = GuidedLegacyZones(
            completionReserve: 1, hardReserve: 0, closingBias: MLXArray([Float(0)]))
        #expect(zones.completionReserve == 1)
        #expect(GuidedGenerationResult.GuardStatus(rawValue: "active") == .active)
    }
}
